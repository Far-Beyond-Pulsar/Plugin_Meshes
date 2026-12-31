//! Loading a mesh file: an engine-native `.mesh` asset, a source model
//! converted on the fly (not on a dedicated server), or one of the engine's
//! embedded primitives.

use std::path::Path;

use helio_mesh_api::MeshUpload;

/// The engine's primitives (SM_Cube, SM_Sphere, ...) as native meshes, embedded
/// so they are always available. They are baked from the engine's models
/// (`assets/meshes/primitives/*.fbx`); the test below holds them to those.
macro_rules! primitives {
    ($($name:literal),*) => {
        const PRIMITIVES: &[(&str, &[u8])] =
            &[$(($name, include_bytes!(concat!("../primitives/", $name, ".mesh")))),*];
    };
}

primitives!(
    "SM_Cube",
    "SM_Sphere",
    "SM_Cylinder",
    "SM_Plane",
    "SM_Torus"
);

fn primitive_bytes(path: &Path) -> Option<&'static [u8]> {
    let stem = path.file_stem()?.to_str()?;
    let (_, bytes) = PRIMITIVES.iter().find(|(name, _)| *name == stem)?;
    Some(bytes)
}

fn embedded_primitive(path: &Path) -> Option<crate::mesh_cache::MeshAssetUpload> {
    crate::mesh_cache::decode_asset(primitive_bytes(path)?).map(|(asset, _)| asset)
}

/// The local bounds of the primitive that `path` names, measured on what is
/// drawn for it: a project may have a model of its own there. Primitives are
/// small, so one that is a source model is converted for it.
pub(crate) fn primitive_bounds(path: &Path) -> Option<crate::mesh_cache::MeshLocalBounds> {
    if is_native(path) {
        return None;
    }
    primitive_bytes(path)?;
    crate::mesh_cache::MeshLocalBounds::from_geometry(&load_source(path)?.geometry)
}

/// Load a mesh file from disk (or an embedded primitive) into a
/// [`MeshUpload`] payload.
///
/// Components call this when they need to load geometry that hasn't been
/// cached yet.  The `path` should already be resolved to an absolute path
/// (use `helio_component::subsystems::resolve_asset_path` first if needed).
pub fn load_mesh_upload(path: &Path) -> Option<MeshUpload> {
    load_mesh_asset_upload(path).map(|asset| asset.geometry)
}

/// Load mesh geometry together with section/material-slot metadata. Direct
/// source formats are converted with section merging enabled, so assigning an
/// FBX path directly to `StaticMeshComponent` preserves its material groups.
pub fn load_mesh_asset_upload(path: &Path) -> Option<crate::mesh_cache::MeshAssetUpload> {
    if !is_native(path) {
        return load_source(path);
    }
    read_native(path).map(|(asset, ..)| asset)
}

/// The native mesh at `path` in memory, its content id and its version.
fn read_native(path: &Path) -> Option<(crate::mesh_cache::MeshAssetUpload, u128, u32)> {
    let (mut asset, id, version) = crate::mesh_cache::read_asset_file(path)?;
    note_native(path, id, version);
    // Meshes baked before UV fallback existed still show UV materials
    // (the file's stored bytes stay as baked).
    crate::mesh_cache::ensure_uv0(&mut asset.geometry);
    Some((asset, id, version))
}

/// [`load_mesh_asset_upload`] for a reader that shares the geometry rather than
/// changes it, and the content id of a native mesh (0 for others): a native
/// mesh is mapped (an older version from its converted geometry in the project's
/// cache), and takes no memory until it is read.
pub fn open_mesh_asset(path: &Path) -> Option<(crate::mesh_cache::MeshAssetFile, u128)> {
    if is_native(path) {
        // Reads the vertices up to the first with a UV: the first, in nearly every mesh.
        if let Some((asset, id)) = crate::mesh_cache::map_asset(path)
            .filter(|(asset, _)| !crate::mesh_cache::lacks_uv0(&asset.vertices))
            .or_else(|| crate::mesh_cache::open_converted(path))
        {
            crate::mesh_cache::prime_content_id_cache(path, id);
            note_memory(path, &asset);
            return Some((asset, id));
        }
        let (asset, id, _) = read_native(path)?;
        let asset = asset.into();
        note_memory(path, &asset);
        return Some((asset, id));
    }
    let asset = load_mesh_asset_upload(path)?;
    let id = crate::mesh_cache::content_id_for_path(path).unwrap_or(0);
    Some((asset.into(), id))
}

/// A native mesh was opened: one held in memory only because of its file's
/// format is told of (`old_mesh_files`), not one of a game's packs.
fn note_memory(path: &Path, asset: &crate::mesh_cache::MeshAssetFile) {
    #[cfg(feature = "prepare")]
    {
        let bytes = asset.vertices.heap_bytes() + asset.indices.heap_bytes();
        if bytes > 0 && crate::mesh_cache::is_old_file(path) {
            crate::old_mesh_files::read_into_memory(path, bytes as u64);
        }
    }
    #[cfg(not(feature = "prepare"))]
    let _ = (path, asset);
}

/// Whether `path` names an engine-native baked mesh (`.mesh`), produced at
/// import time: loaded directly, no conversion or options (issues #391/#409).
fn is_native(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("mesh")
}

/// After a load of the native mesh at `path`: its content id is known, so
/// `MeshAssetPath::content_id`'s later resolve, driven by SceneDB's GPU-mirror
/// write dispatch, is a warm hit (Pulsar-Native#658). A v1 file, whose id had to
/// be hashed, is rewritten as the current version, which stores it. That is an
/// optimization: a failure (a read-only project) changes nothing for the load.
fn note_native(path: &Path, id: u128, version: u32) {
    if version == 1 {
        if let Err(error) = crate::mesh_cache::upgrade_asset(path) {
            tracing::debug!("[meshes] {}: not upgraded: {error}", path.display());
        }
    }
    crate::mesh_cache::prime_content_id_cache(path, id);
}

/// A source model converted, or an embedded primitive.
fn load_source(path: &Path) -> Option<crate::mesh_cache::MeshAssetUpload> {
    #[cfg(feature = "gpu")]
    if engine_fs::virtual_fs::exists(path).unwrap_or(false) {
        return convert_model(path);
    }

    let primitive = embedded_primitive(path);
    if primitive.is_none() && cfg!(not(feature = "gpu")) {
        tracing::warn!(
            "[meshes] {}: this build converts no source models, so the mesh has no geometry; \
             import it as a `.mesh`",
            path.display()
        );
    }
    primitive
}

/// A source model converted on the fly, its sections merged.
#[cfg(feature = "gpu")]
fn convert_model(path: &Path) -> Option<crate::mesh_cache::MeshAssetUpload> {
    let cfg = helio_asset_compat::LoadConfig {
        flip_uv_y: true,
        merge_meshes: true,
        import_scale: glam::Vec3::ONE,
        // A mesh asset keeps no texels.
        load_textures: false,
        repair_stretched_uvs: false,
        vertex_colors: None,
        rig_node_animations: false,
        ..Default::default()
    };
    let scene = helio_asset_compat::load_scene_file_with_config(path, cfg).ok()?;
    crate::mesh_cache::mesh_asset_from_converted_scene(scene)
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    /// The embedded primitives are the engine's models converted. After a
    /// change to a model, run this with `BAKE_PRIMITIVES=1` to write them again.
    #[test]
    fn the_embedded_primitives_are_the_engines_models() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for (name, bytes) in PRIMITIVES {
            let model = root
                .join("../../../../assets/meshes/primitives")
                .join(name)
                .with_extension("fbx");
            let want = convert_model(&model).expect("the model converts");
            if std::env::var_os("BAKE_PRIMITIVES").is_some() {
                let id = crate::mesh_cache::content_id_for_bytes(&want.geometry);
                let baked = crate::mesh_cache::encode_asset(&want, id);
                let to = root.join("primitives").join(name).with_extension("mesh");
                engine_fs::virtual_fs::save_file(&to, &baked).expect("written");
                continue;
            }
            let (got, _) = crate::mesh_cache::decode_asset(bytes).expect("a native mesh");
            assert_eq!(got.geometry.indices, want.geometry.indices, "{name}");
            assert_eq!(got.sections, want.sections, "{name}");
            assert_eq!(
                got.geometry.vertices.len(),
                want.geometry.vertices.len(),
                "{name}"
            );
            for (g, w) in got.geometry.vertices.iter().zip(&want.geometry.vertices) {
                let near =
                    |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
                assert!(near(&g.position, &w.position), "{name}: {g:?} {w:?}");
                assert!(near(&g.tex_coords0, &w.tex_coords0), "{name}: {g:?} {w:?}");
            }
        }
    }
}
