//! Skinned meshes whose link resolves to something else since they attached: a
//! mesh renamed, or indexed after the component that names it.

use std::collections::HashMap;

use pulsar_scenedb::{AssetId, Entity, World};

use super::{asset_id_for_ref, SkeletalMeshComponent};

/// Attach again every skinned mesh whose link now resolves to another file.
///
/// A link that stopped resolving (its file removed, or gone for the moment of a
/// rename) keeps what it resolved to, so a drawn mesh stays drawn until the
/// link is written or the level loads again.
pub fn relink_skeletal_meshes(world: &mut World) -> usize {
    // One lookup a mesh: many components share one.
    let mut resolved: HashMap<String, AssetId> = HashMap::new();
    let mut moved: Vec<Entity> = Vec::new();
    for (entity, component) in world.query::<&SkeletalMeshComponent>() {
        let Some(mesh) = &component.mesh else {
            continue;
        };
        let now = *resolved
            .entry(mesh.as_str().to_string())
            .or_insert_with(|| asset_id_for_ref(Some(mesh)));
        if !now.is_zero() && now != component.mesh_asset_id {
            moved.push(entity);
        }
    }
    for &entity in &moved {
        if let Some(mut component) = world.get_mut::<SkeletalMeshComponent>(entity) {
            component.attach_assets();
        }
    }
    moved.len()
}
