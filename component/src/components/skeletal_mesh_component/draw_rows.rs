//! The skinned mesh as the drawers read it: its derived draw row.

use super::*;
use crate::components::StaticMeshDraw;
use crate::components::static_mesh_draw::key_words;

fn skeletal_mesh_draw_dispatch(
    mirror: &pulsar_scenedb::gpu::GpuMirrorHandle,
    row: u32,
    data: *const (),
    is_new_insert: bool,
) {
    // SAFETY: SceneDB invokes the registration only for this component id.
    let component = unsafe { &*(data as *const SkeletalMeshComponent) };
    pulsar_scenedb::gpu::write_derived_row(mirror, row, &skinned_draw(component), is_new_insert);
}

fn skeletal_mesh_draw_clear(mirror: &pulsar_scenedb::gpu::GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<StaticMeshDraw>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<SkeletalMeshComponent>,
        dispatch: skeletal_mesh_draw_dispatch,
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<SkeletalMeshComponent>,
        clear: skeletal_mesh_draw_clear,
    }
}

/// The draw data for the skinned `mesh`: each section with its own slot's
/// material row.
pub(super) fn skinned_draw(mesh: &SkeletalMeshComponent) -> StaticMeshDraw {
    let clusters = mesh.clusters();
    StaticMeshDraw {
        bounds_local: mesh.bounds_local,
        flags: helio_mesh_api::INSTANCE_FLAG_MOVABLE
            | helio_mesh_api::INSTANCE_FLAG_SKINNED
            | if mesh.receives_decals {
                0
            } else {
                helio_mesh_api::INSTANCE_FLAG_NO_DECALS
            }
            | clusters.map_or(0, |_| helio_mesh_api::INSTANCE_FLAG_VIRTUAL_GEOMETRY),
        vg_asset: key_words(clusters.map_or(0, |clusters| clusters.content)),
        // Skinned meshes have no impostors.
        impostor: [0; 4],
        sections: mesh.mesh_sections.iter().map(Into::into).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene join draws a section with the row its `material_slot` names.
    #[test]
    fn each_section_of_a_skinned_mesh_draws_with_its_own_slot() {
        let mut mesh = SkeletalMeshComponent::default();
        mesh.mesh_sections = [(0, 3, 2), (3, 6, 0), (9, 3, 1)]
            .map(|(first_index, index_count, material_slot)| MeshSection {
                first_index,
                index_count,
                material_slot,
            })
            .to_vec();
        let drawn: Vec<_> = skinned_draw(&mesh)
            .sections
            .iter()
            .map(|s| (s.first_index, s.index_count, s.material_slot))
            .collect();
        assert_eq!(drawn, [(0, 3, 2), (3, 6, 0), (9, 3, 1)]);
    }

    /// Every section of a skinned mesh draws with its own slot's material: a
    /// row a slot, since the scene join skips a section whose slot has none.
    #[test]
    fn each_material_slot_of_a_skinned_mesh_has_the_material_the_asset_names() {
        use crate::mesh_materials::{MeshMaterialInstances, MeshMaterialRows, skinned_sources};
        use pulsar_scenedb::World;

        let slot = |material: Option<&str>| skeletal_assets::skmesh::MaterialSlot {
            id: 0,
            name: String::new(),
            material_id: None,
            material: material.map(str::to_string),
        };
        let slots = [
            slot(Some("materials/hull.mat")),
            slot(None),
            slot(Some("materials/gear.mat")),
        ];
        let sources = skinned_sources(&slots, |_| None);
        let assets: Vec<_> = sources.iter().map(|source| source.asset.as_str()).collect();
        assert_eq!(assets, ["materials/hull.mat", "", "materials/gear.mat"]);

        // An id wins over the path beside it: the file may have moved.
        let mut moved = slot(Some("materials/hull.mat"));
        moved.material_id = Some(Default::default());
        let found = skinned_sources(&[moved], |_| Some("elsewhere/hull.mat".into()));
        assert_eq!(found[0].asset, "elsewhere/hull.mat");

        let mut world = World::new();
        let mut instances = MeshMaterialInstances::default();
        let entity = world.spawn();
        world.insert(entity, SkeletalMeshComponent::default());
        instances.step(&mut world);
        let rows = |world: &World| world.get::<MeshMaterialRows>(entity).unwrap().rows.clone();
        assert_eq!(
            rows(&world).len(),
            1,
            "the default until the mesh has loaded"
        );
        world
            .get_mut::<SkeletalMeshComponent>(entity)
            .unwrap()
            .slot_materials = sources.into();
        instances.step(&mut world);
        let held = rows(&world);
        assert_eq!(held.len(), 3);
        assert!(held[0] != held[1] && held[1] != held[2] && held[0] != held[2]);
        // A new pose alone changes none of them.
        world
            .get_mut::<SkeletalMeshComponent>(entity)
            .unwrap()
            .show_pose(Arc::from(Vec::<String>::new()), Vec::new());
        instances.step(&mut world);
        assert_eq!(rows(&world), held);
    }
}
