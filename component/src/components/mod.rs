//! The meshes' SceneDB components: static meshes and the draw rows derived
//! from them, skeletal meshes, authored LOD levels and virtual-geometry
//! overrides.

mod instanced_mesh_component;
mod lod_component;
mod skeletal_mesh_component;
mod spline_mesh_component;
mod static_mesh_component;
#[cfg(feature = "gpu")]
mod static_mesh_draw;
mod virtual_geometry_component;

#[cfg(feature = "gpu")]
// Tools resolve a slot outside a world (thumbnails, the asset viewer).
pub use crate::mesh_materials::{resolve_slot_material, still_slot_material};
pub use instanced_mesh_component::*;
pub use lod_component::*;
pub use skeletal_mesh_component::*;
pub use spline_mesh_component::*;
pub use static_mesh_component::*;
#[cfg(feature = "gpu")]
pub use static_mesh_draw::*;
pub use virtual_geometry_component::*;

/// Ask, on a level's loader thread, what attaching the component `class_name`
/// saved as `data` asks about its asset files, so that the thread that writes
/// the world finds the answers kept
/// (`engine_backend::scene::game_hooks::AssetReadAheadRegistration`).
pub fn read_assets_ahead(class_name: &str, data: &serde_json::Value) {
    let mesh = |data: &serde_json::Value| {
        if let Some(path) = data.get("mesh_asset").and_then(serde_json::Value::as_str) {
            mesh_asset_id(&MeshAssetPath::new(path));
        }
    };
    match class_name {
        "StaticMeshComponent" => mesh(data),
        "LODComponent" => {
            let levels = data.get("lod_levels").and_then(serde_json::Value::as_array);
            for level in levels.into_iter().flatten() {
                mesh(level);
            }
        }
        SKELETAL_MESH_COMPONENT => skeletal_mesh_component::read_skeletal_mesh_ahead(data),
        _ => {}
    }
}
