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

fn embedded_primitive(path: &Path) -> Option<crate::mesh_cache::MeshAssetUpload> {
    let stem = path.file_stem()?.to_str()?;
    let (_, bytes) = PRIMITIVES.iter().find(|(name, _)| *name == stem)?;
    crate::mesh_cache::decode_asset(bytes).map(|(asset, _)| asset)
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
    // Engine-native baked mesh asset (`.mesh`), produced at import time from the
    // source model. Load it directly — no conversion or options (issues #391/#409).
    if path.extension().and_then(|e| e.to_str()) == Some("mesh") {
        let bytes = engine_fs::virtual_fs::read_file(path).ok()?;
        let (mut asset, id) = crate::mesh_cache::decode_asset(&bytes)?;

        // Content-id provenance (Pulsar-Native#658): prime the memoization
        // cache now, from the id `decode` just produced (read directly for
        // v2-v5, computed on the fly for v1) — so `MeshAssetPath::content_id`'s
        // later resolve, driven by SceneDB's GPU-mirror write dispatch, is
        // a warm hit instead of a second cold hash of this same file.
        crate::mesh_cache::prime_content_id_cache(path, id);

        // v1 backfill: a file with no header id gets upgraded to v5 in
        // place, atomically (write to a sibling temp file, then rename —
        // never a partial/torn write visible to a concurrent reader) so
        // the NEXT load reads the id straight from the header instead of
        // re-hashing. Best-effort: any failure here (read-only project
        // dir, concurrent access, etc.) is silently ignored -- the load
        // itself already succeeded with a correct in-memory id, and the
        // upgrade is a pure optimization, never load-bearing.
        if bytes.len() >= 8 && u32::from_le_bytes(bytes[4..8].try_into().unwrap_or_default()) == 1 {
            let upgraded = crate::mesh_cache::encode_asset(&asset, id);
            let tmp = path.with_extension("mesh.tmp");
            if engine_fs::virtual_fs::write_file(&tmp, &upgraded).is_ok() {
                let _ = engine_fs::virtual_fs::rename(&tmp, path);
            }
        }

        // Meshes baked before UV fallback existed still show UV materials
        // (applied after the backfill so the file's stored bytes stay as baked).
        crate::mesh_cache::ensure_uv0(&mut asset.geometry);
        return Some(asset);
    }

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
                engine_fs::virtual_fs::write_file(&to, &baked).expect("written");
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
