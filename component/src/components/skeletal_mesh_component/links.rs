//! Skinned meshes whose link resolves to something else since they attached: a
//! mesh renamed, or indexed after the component that names it.

use std::collections::HashMap;

use pulsar_scenedb::{AssetId, Entity, World};

use super::{
    ProjectFile, SkeletalMeshComponent, asset_id_of_file, file_for_ref, path_for_ref, rest_pose,
};

/// Attach again every skinned mesh whose link now resolves to another file, and
/// load again those whose skeleton does (its rest pose is read with the mesh).
///
/// A link that stopped resolving (its file removed, or gone for the moment of a
/// rename) keeps what it resolved to, so a drawn mesh stays drawn until the
/// link is written or the level loads again.
pub fn relink_skeletal_meshes(world: &mut World) -> usize {
    // One lookup a mesh: many components share one.
    let mut resolved: HashMap<String, AssetId> = HashMap::new();
    let mut skeletons: HashMap<String, Option<ProjectFile>> = HashMap::new();
    let mut moved: Vec<Entity> = Vec::new();
    let mut unrested: Vec<(Entity, ProjectFile)> = Vec::new();
    for (entity, component) in world.query::<&SkeletalMeshComponent>() {
        let Some(mesh) = &component.mesh else {
            continue;
        };
        let now = *resolved
            .entry(mesh.as_str().to_string())
            .or_insert_with(|| {
                path_for_ref(mesh).map_or(AssetId::ZERO, |path| asset_id_of_file(&path))
            });
        if !now.is_zero() && now != component.mesh_asset_id {
            moved.push(entity);
        } else if let Some(skeleton) = &component.mesh_skeleton {
            let file = skeletons
                .entry(skeleton.as_str().to_string())
                .or_insert_with(|| file_for_ref(skeleton));
            if let Some(file) = file {
                if component.skeleton_file.as_ref() != Some(&*file) {
                    unrested.push((entity, file.clone()));
                }
            }
        }
    }
    for &entity in &moved {
        if let Some(mut component) = world.get_mut::<SkeletalMeshComponent>(entity) {
            component.attach_assets();
        }
    }
    let mut entities = Vec::with_capacity(unrested.len());
    for (entity, file) in unrested {
        if let Some(mut component) = world.get_mut::<SkeletalMeshComponent>(entity) {
            component.skeleton_file = Some(file);
            entities.push(entity);
        }
    }
    rest_pose::reload_meshes(world, &entities);
    moved.len() + entities.len()
}
