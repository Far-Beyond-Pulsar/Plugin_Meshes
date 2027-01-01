//! What draws the meshes: their features, the scene join and its columns.

use super::*;

use engine_backend::scene::ObjectJoinContext;
use helio_pass_object_batch::scene_join::{SceneJoin, SceneJoinKeys};
use pulsar_scenedb::gpu::BufferKey;

/// The meshes' features (the tracer of ray streams last: it adds no node).
pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new()
        .with(helio_pass_object_batch::ObjectBatchFeature)
        .with(helio_pass_occlusion_cull::MeshCulling)
        .with(helio_pass_baked_visibility::BakedVisibilityFeature)
        .with(helio_pass_gbuffer::GBufferDrawers)
        .with(helio_pass_gbuffer::SelectionDrawers)
        .with(helio_pass_shadow::ShadowDrawers)
        .with(helio_pass_forward_lit::ForwardDrawers)
        .with(helio_pass_transparent::TransparentDrawers)
        .with(helio_pass_vg::VgFeature)
        .with(helio_pass_impostor::ImpostorFeature)
        .with(helio_pass_instance_sets::InstanceSetsFeature)
        .with(helio_pass_mesh_rays::MeshRays)
}

/// The meshes' features read no project settings through the renderer
/// config: virtual geometry's come in with its runtime ([`host_part`]),
/// shadows' with the lights' `ShadowSettings`.
///
/// The one setting it adds is for the render graph pin probe: the virtual
/// geometry node builds its chain only for a runtime, so a config that has
/// none (the probe's, made from the plugins' settings alone) gets an idle
/// placeholder runtime, and the node's pins are those of the chain. A
/// renderer's config has the host part's runtime before this runs
/// ([`host_part::MeshesHostPart`] configures first), and a setting already
/// there is left alone. The impostor nodes likewise get a runtime with no
/// atlas.
pub fn configure_renderer(mut config: helio::RendererConfig) -> helio::RendererConfig {
    if config
        .features
        .get::<helio_pass_impostor::ImpostorRuntime>()
        .is_none()
    {
        config
            .features
            .insert(helio_pass_impostor::ImpostorRuntime::default());
    }
    if config
        .features
        .get::<helio_vg_stream::VgSettings>()
        .is_none()
    {
        config
            .features
            .insert(helio_vg_stream::VgSettings::for_runtime(probe_runtime()));
    }
    config
}

/// The idle runtime a config without one gets ([`configure_renderer`]). The
/// runtimes are found by id while one is alive, so one is kept.
fn probe_runtime() -> &'static helio_vg_stream::VgRuntime {
    static RUNTIME: std::sync::OnceLock<helio_vg_stream::VgRuntime> = std::sync::OnceLock::new();
    RUNTIME.get_or_init(helio_vg_stream::VgRuntime::default)
}

/// Where the meshes' authored rows live, for the scene join: the engine's
/// object rows (owner links, generations, visibility, transforms) and the
/// mesh geometry handles and derived draw rows this crate's components
/// register (`StaticMeshComponent`, `StaticMeshDraw`, the skeletal skin).
pub fn scene_join_keys(context: &ObjectJoinContext) -> SceneJoinKeys {
    // A var-len field's handle table is its pool key + `::handles`.
    SceneJoinKeys {
        owners: context.owners,
        generations: context.generations,
        hidden: context.hidden,
        transforms: context.transforms,
        vertex_handles: BufferKey::of("builtin_mesh_vertex::handles"),
        index_handles: BufferKey::of("builtin_mesh_index::handles"),
        mesh_bounds: BufferKey::of(MESH_BOUNDS_BUFFER),
        mesh_flags: BufferKey::of(MESH_FLAGS_BUFFER),
        section_handles: BufferKey::of("static_mesh_draw_sections::handles"),
        mesh_sections: BufferKey::of(MESH_SECTIONS_BUFFER),
        material_row_handles: BufferKey::of("mesh_material_rows::handles"),
        material_rows: BufferKey::of(mesh_materials::MESH_MATERIAL_ROWS_BUFFER),
        material_keys: BufferKey::of(helio_mats::instance::MATERIAL_KEYS),
    }
}

/// Registers the SceneDB columns the scene join reads.
pub fn register_columns(
    store: &mut pulsar_scenedb::gpu::SceneGpuStore,
    device: &std::sync::Arc<wgpu::Device>,
) {
    // Capacities are initial capacities only; growable registration owns
    // GPU storage and deduplication.
    StaticMeshComponent::register_gpu_columns_growable(store, 4096, device);
    // Authored mesh LOD levels: source rows of the per-view LOD selection
    // (separate from virtual geometry's own LOD).
    LODComponent::register_gpu_columns_growable(store, 1024, device);
    // Per-instance virtual-geometry overrides, joined to mesh instances by
    // the VirtualGeometryInstances derivation (`vg_instance_overrides`).
    VirtualGeometryOverrideRow::register_gpu_columns_growable(store, 256, device);
    SkeletalMeshComponent::register_gpu_columns_growable(store, 128, device);
    // The scene join's inputs; the object rows passes draw are the join's
    // output, not SceneDB's.
    StaticMeshDraw::register_gpu_columns_growable(store, 4096, device);
    // Each mesh's slots' rows of the material table, and the table itself:
    // the instances' rows.
    mesh_materials::MeshMaterialRows::register_gpu_columns_growable(store, 4096, device);
    helio_mats::instance::register_columns(store, device);
}

/// The meshes' scene join (`ObjectJoinRegistration`).
pub fn scene_join(
    device: &wgpu::Device,
    context: &ObjectJoinContext,
) -> Box<dyn helio_scene_join::SceneDerivation> {
    Box::new(SceneJoin::new(device, scene_join_keys(context)))
}

/// Whether a mesh drawn with a shader graph that reads the frame clock is in
/// `world` (it animates). The answer changes when a mesh does or when an
/// instance binds its material.
pub fn meshes_read_time(world: &World) -> bool {
    // The host asks again whenever a component it watches changes, which a
    // level load does every frame. Instances are shared, so look at the
    // materials first: with none that reads the clock no mesh can, and the
    // meshes are not walked.
    profiling::profile_scope!("meshes: animated check");
    let timed = world
        .query::<&helio_mats::instance::MaterialInstanceComponent>()
        .any(|(_, instance)| instance.reads_time());
    if !timed {
        return false;
    }
    world
        .query::<&StaticMeshComponent>()
        .filter(|(instance, _)| pulsar_scene_model::attachments::is_enabled(world, *instance))
        .any(|(entity, _)| {
            let instances = world.get::<mesh_materials::MeshMaterials>(entity);
            instances
                .into_iter()
                .flat_map(|held| held.0.iter())
                .any(|instance| {
                    world
                        .get::<helio_mats::instance::MaterialInstanceComponent>(*instance)
                        .is_some_and(|instance| instance.reads_time())
                })
        })
}

#[cfg(test)]
mod tests {
    /// The join reads these rows with fixed layouts; a drift here must fail
    /// a test, not draw garbage.
    #[test]
    fn the_rows_the_scene_join_reads_have_its_layouts() {
        use helio_pass_object_batch::scene_join as join;
        use pulsar_scene_model::attachments::ComponentOwner;
        use pulsar_scene_model::{ObjectHidden, TransformRow};
        use std::mem::size_of;
        assert_eq!(size_of::<ComponentOwner>() as u64, join::OWNER_ROW_BYTES);
        assert_eq!(size_of::<ObjectHidden>() as u64, join::HIDDEN_ROW_BYTES);
        assert_eq!(size_of::<TransformRow>() as u64, join::TRANSFORM_ROW_BYTES);
        assert_eq!(
            size_of::<pulsar_scenedb::gpu::VarLenHandle>() as u64,
            join::HANDLE_ROW_BYTES
        );
        assert_eq!(
            size_of::<super::MeshSectionDraw>() as u64,
            join::MESH_SECTION_ROW_BYTES
        );
        assert_eq!(size_of::<[f32; 4]>() as u64, join::OWNER_BOUNDS_ROW_BYTES);
        assert_eq!(size_of::<u32>() as u64, join::MESH_FLAGS_ROW_BYTES);
        assert_eq!(
            size_of::<helio_mats::instance::MaterialKeyComponent>() as u64,
            join::MATERIAL_KEY_ROW_BYTES
        );
    }
}
