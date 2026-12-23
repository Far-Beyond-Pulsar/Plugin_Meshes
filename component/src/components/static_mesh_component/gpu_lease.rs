//! A loaded mesh's geometry made resident on the GPU for a view that shows it
//! without a component (an authored LOD level).

use helio_mesh_api::PackedVertex;
use pulsar_scenedb::AssetId;
use pulsar_scenedb::gpu::{BufferKey, GpuMirrorHandle, InternedGpuLease};
use pulsar_scenedb::handle_ledger::HandleId;

use super::LoadedMesh;

/// A view's lease on a streamed mesh's geometry in SceneDB's shared GPU
/// pools. It shares ranges with ordinary StaticMeshComponents and releases
/// them when this view stops selecting the asset.
pub struct LoadedMeshGpuLease {
    pub vertices: InternedGpuLease<PackedVertex>,
    pub indices: InternedGpuLease<u32>,
}

impl LoadedMeshGpuLease {
    pub fn vertex_range(&self) -> pulsar_scenedb::gpu::VarLenHandle {
        self.vertices.range()
    }

    pub fn index_range(&self) -> pulsar_scenedb::gpu::VarLenHandle {
        self.indices.range()
    }
}

/// Make a selected LOD's cooked geometry resident in the same content-addressed
/// GPU pools ordinary mesh components use. The returned lease is view-owned;
/// dropping it returns its references to SceneDB's shared pool allocator.
pub fn acquire_mesh_asset_gpu_lease(
    mirror: &GpuMirrorHandle,
    asset: AssetId,
    mesh: &LoadedMesh,
) -> Result<LoadedMeshGpuLease, String> {
    let identity = HandleId(if mesh.tiled_key != 0 {
        mesh.tiled_key
    } else if mesh.content_id != 0 {
        mesh.content_id
    } else {
        asset.0
    });
    if identity.is_zero() {
        return Err("mesh geometry has no stable content identity".into());
    }
    let store = mirror.store();
    let vertex_pool = store
        .interned_var_len_pool::<PackedVertex>(BufferKey::of("builtin_mesh_vertex"))
        .ok_or_else(|| "SceneDB mesh vertex pool is not registered".to_owned())?;
    let vertices = vertex_pool
        .acquire_shared(mirror.queue(), identity, &mesh.vertices)
        .map_err(|error| format!("could not allocate LOD vertices: {error}"))?;
    store.sync_var_len_pool(
        BufferKey::of("builtin_mesh_vertex"),
        vertex_pool.underlying(),
    );
    let index_pool = store
        .interned_var_len_pool::<u32>(BufferKey::of("builtin_mesh_index"))
        .ok_or_else(|| "SceneDB mesh index pool is not registered".to_owned())?;
    let indices = index_pool
        .acquire_shared(mirror.queue(), identity, &mesh.indices)
        .map_err(|error| format!("could not allocate LOD indices: {error}"))?;
    store.sync_var_len_pool(BufferKey::of("builtin_mesh_index"), index_pool.underlying());
    Ok(LoadedMeshGpuLease { vertices, indices })
}
