//! What a bake reads of a standalone host's world, and the visibility bake.

use std::sync::Arc;

use helio_mesh_api::MeshUpload;
use helio_pass_baked_visibility::{BakedVisibility, PvsConfig};
use pulsar_nebula::bakers::core::{BakeMesh, MaterialDesc, SceneGeometry};
use pulsar_nebula::baking::BakeError;
use pulsar_nebula::ByteStore;

use crate::{MeshComponent, StaticObjectComponent};

/// Bake `scene`'s visibility now (blocking) on the renderer's device and cull
/// with it from the next frame: installs the result as the renderer's
/// [`BakedVisibility`], which rebuilds the graph with the node that publishes
/// it (the graph's features must include [`crate::features`]). `store` keeps
/// it between runs under `scene_name`.
pub fn bake_visibility(
    renderer: &mut helio::Renderer,
    scene: &SceneGeometry,
    config: &PvsConfig,
    scene_name: &str,
    store: Option<&dyn ByteStore>,
) -> Result<(), BakeError> {
    let pvs = helio_pass_baked_visibility::run_bake_blocking(
        renderer.device(),
        renderer.queue(),
        scene,
        config,
        scene_name,
        store,
    )?;
    renderer.set_feature(BakedVisibility::new(Arc::clone(&pvs)));
    Ok(())
}

/// A mesh with a world-space transform as the bake's input
/// ([`BakeMesh`]), for the object at `object_row` (its
/// `static_objects` row, the entity's index; `None`: geometry that occludes
/// and bounces light but gets no lightmap).
///
/// Positions are pre-multiplied by `transform` so the baker receives world-space
/// geometry.  Normals are rotated by the inverse-transpose to handle non-uniform
/// scaling. Use `SceneGeometry::add_mesh` to add the returned mesh to your scene.
///
/// # Example
/// ```rust,ignore
/// let mut scene = SceneGeometry::new();
/// scene.add_mesh(mesh_upload_to_bake(&box_mesh([0.0,0.0,0.0], [5.0,0.1,5.0]),
///                                    glam::Mat4::IDENTITY, Some(row)));
/// bake_visibility(&mut renderer, &scene, &PvsConfig::default(), "my_scene", None)?;
/// ```
pub fn mesh_upload_to_bake(
    upload: &helio_mesh_api::MeshUpload,
    transform: glam::Mat4,
    object_row: Option<u32>,
) -> BakeMesh {
    fn unpack_snorm8(b: u8) -> f32 {
        (b as i8) as f32 / 127.0
    }
    let normal_mat = glam::Mat3::from_mat4(transform).inverse().transpose();

    let id = object_row.map_or(uuid::Uuid::nil(), helio_mesh_api::bake_mesh_id);

    // The lightmap UVs are the mesh's UV1 channel, the unique [0,1] layout
    // the G-buffer drawer reads too; a mesh without one (all zero) gets no
    // lightmap (it still occludes and reflects light in the bake). Tiled
    // UV0 is not a lightmap layout: its texels would overlap.
    let has_uv1 = upload.vertices.iter().any(|v| v.tex_coords1 != [0, 0]);
    let lightmap_uvs = has_uv1.then(|| upload.vertices.iter().map(|v| v.lightmap_uv()).collect());

    BakeMesh {
        id,
        positions: upload
            .vertices
            .iter()
            .map(|v| {
                transform
                    .transform_point3(glam::Vec3::from_array(v.position))
                    .to_array()
            })
            .collect(),
        normals: upload
            .vertices
            .iter()
            .map(|v| {
                let p = v.normal;
                let n = glam::Vec3::new(
                    unpack_snorm8(p as u8),
                    unpack_snorm8((p >> 8) as u8),
                    unpack_snorm8((p >> 16) as u8),
                );
                (normal_mat * n).normalize_or_zero().to_array()
            })
            .collect(),
        uvs: upload.vertices.iter().map(|v| v.tex_coords0).collect(),
        lightmap_uvs,
        indices: upload.indices.clone(),
        material_ids: vec![0u32; upload.indices.len() / 3],
        world_transform: Default::default(),
    }
}

/// The bake materials [`bake_scene_from_world`] gives a mesh, by index: what
/// blocks light and sight for good, and what does not.
const BLOCKS: u32 = 0;
const LETS_THROUGH: u32 = 1;

fn bake_materials() -> Vec<MaterialDesc> {
    vec![
        MaterialDesc::default(),
        MaterialDesc {
            casts_shadows: false,
            ..Default::default()
        },
    ]
}

/// Whether an object hides what is behind it wherever the camera is and for as
/// long as the bake is used: not one that moves, is blended or is cut out.
fn blocks_sight(object_flags: u32, material_flags: u32) -> bool {
    const SEEN_THROUGH: u32 = helio_mats::FLAG_ALPHA_BLEND
        | helio_mats::FLAG_ALPHA_TEST
        | helio_mats::FLAG_TRANSPARENT_ONLY;
    object_flags & helio_mesh_api::INSTANCE_FLAG_MOVABLE == 0 && material_flags & SEEN_THROUGH == 0
}

/// Project a SceneDB world into the [`SceneGeometry`] a bake reads
/// (Helio#256): every drawn object (`StaticObjectRow` and the
/// `MeshComponent` it references, in world space, keyed by its object row)
/// and every live light (`helio_light_host::add_bake_lights`). The renderer
/// itself never traverses scene entities.
///
/// Call it after the scene is populated, and hand the result to
/// [`bake_visibility`] or `helio_light_host::bake_lighting`. Objects whose
/// mesh row is gone (a stale generation) are skipped.
pub fn bake_scene_from_world(world: &pulsar_scenedb::World) -> SceneGeometry {
    use helio_mats::host_rows::MaterialComponent;
    let meshes: std::collections::HashMap<u32, (u32, &MeshComponent)> = world
        .query::<&MeshComponent>()
        .map(|(entity, mesh)| (entity.index(), (entity.generation(), mesh)))
        .collect();
    let materials: std::collections::HashMap<u32, u32> = world
        .query::<&MaterialComponent>()
        .map(|(entity, material)| (entity.index(), material.flags))
        .collect();
    let mut scene = SceneGeometry::new();
    scene.materials = bake_materials();
    for (entity, object) in world.query::<&StaticObjectComponent>() {
        let Some(&(generation, mesh)) = meshes.get(&object.mesh_slot) else {
            continue;
        };
        // Object rows store `generation + 1` so zero means "never written".
        if generation.wrapping_add(1) != object.mesh_generation {
            continue;
        }
        let upload = MeshUpload {
            vertices: mesh.vertices.clone(),
            indices: mesh.indices.clone(),
        };
        let transform = glam::Mat4::from_cols_array_2d(&object.transform);
        let mut baked = mesh_upload_to_bake(&upload, transform, Some(entity.index()));
        let material_flags = materials.get(&object.material_slot).copied().unwrap_or(0);
        baked
            .material_ids
            .fill(if blocks_sight(object.flags, material_flags) {
                BLOCKS
            } else {
                LETS_THROUGH
            });
        scene.add_mesh(baked);
    }
    helio_light_host::add_bake_lights(world, &mut scene);
    scene
}

#[cfg(test)]
mod bake_scene_tests {
    use super::*;
    use helio_components::WorldRows;
    use helio_light_api::LightRow;
    use helio_light_api::{GpuLight, LightType};
    use helio_mesh_api::PackedVertex;
    use helio_mesh_api::StaticObjectRow;
    use pulsar_nebula::bakers::core::LightSourceKind;

    fn vertex(position: [f32; 3]) -> PackedVertex {
        PackedVertex {
            position,
            ..Default::default()
        }
    }

    #[test]
    fn what_moves_or_is_seen_through_blocks_no_sight() {
        assert!(blocks_sight(0, helio_mats::FLAG_DOUBLE_SIDED));
        assert!(!blocks_sight(helio_mesh_api::INSTANCE_FLAG_MOVABLE, 0));
        for seen_through in [
            helio_mats::FLAG_ALPHA_BLEND,
            helio_mats::FLAG_ALPHA_TEST,
            helio_mats::FLAG_TRANSPARENT_ONLY,
        ] {
            assert!(!blocks_sight(0, seen_through));
        }
    }

    /// Helio#256: the bake input comes from SceneDB rows, in world space,
    /// and skips what is not really there.
    #[test]
    fn projects_objects_and_live_lights_from_the_world() {
        let mut world = pulsar_scenedb::World::new();
        let mesh = world.spawn();
        world.insert(
            mesh,
            MeshComponent {
                vertices: vec![
                    vertex([0.0, 0.0, 0.0]),
                    vertex([1.0, 0.0, 0.0]),
                    vertex([0.0, 1.0, 0.0]),
                ],
                indices: vec![0, 1, 2],
            },
        );
        let object = |mesh_generation: u32, offset: f32| {
            StaticObjectRow::new(
                mesh.index(),
                mesh_generation,
                0,
                1,
                glam::Mat4::from_translation(glam::Vec3::new(offset, 0.0, 0.0)),
                [offset, 0.0, 0.0, 1.0],
                3,
                0,
                0,
                0,
                0,
                0,
            )
        };
        let live = world.spawn();
        world.insert_row(live, object(mesh.generation().wrapping_add(1), 10.0));
        // A row pointing at a mesh generation that no longer exists.
        let stale = world.spawn();
        world.insert_row(stale, object(mesh.generation().wrapping_add(2), 20.0));

        let sun = GpuLight {
            light_type: LightType::Directional as u32,
            direction_outer: [0.0, -1.0, 0.0, 0.0],
            color_intensity: [1.0, 0.9, 0.8, 3.0],
            ..GpuLight::default()
        };
        let sun_entity = world.spawn();
        world.insert_row(sun_entity, LightRow::from(sun));
        let vacant = world.spawn();
        world.insert_row(
            vacant,
            LightRow::from(GpuLight {
                color_intensity: [0.0; 4],
                ..GpuLight::default()
            }),
        );

        let scene = bake_scene_from_world(&world);
        assert_eq!(scene.meshes.len(), 1, "stale object rows are skipped");
        assert_eq!(
            scene.meshes[0].id,
            helio_mesh_api::bake_mesh_id(live.index()),
            "a mesh is keyed by its object's row"
        );
        assert_eq!(
            scene.meshes[0].positions[1],
            [11.0, 0.0, 0.0],
            "positions are world space"
        );
        assert_eq!(scene.meshes[0].indices, vec![0, 1, 2]);
        assert_eq!(scene.lights.len(), 1, "dark rows are not lights");
        assert!(
            matches!(scene.lights[0].kind, LightSourceKind::Directional { direction } if direction == [0.0, -1.0, 0.0])
        );
        assert_eq!(scene.lights[0].intensity, 3.0);
        assert!(
            !scene.lights[0].casts_shadows,
            "GpuLight::default() requests no shadow"
        );
    }
}
