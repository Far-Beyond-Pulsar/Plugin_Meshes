//! A stand-in without some of its objects: those that play destroyed or changed.

use std::collections::BTreeSet;
use std::path::Path;

use engine_fs::virtual_fs;
use helio_component::subsystems::resolve_asset_path;

use super::reduce::compact;
use crate::components::{
    MeshAssetPath, MeshGeometryKey, StaticMeshComponent, local_bounding_sphere_from_bounds,
};
use crate::mesh_cache::{MeshAssetUpload, MeshLocalBounds, content_id_for_bytes};

/// Write [`StandIn::owners`](super::StandIn::owners) to `path`.
pub fn write_owners(path: &Path, owners: &[u32]) -> Result<(), String> {
    let bytes: Vec<u8> = owners.iter().flat_map(|it| it.to_le_bytes()).collect();
    virtual_fs::save_file(path, &bytes).map_err(|error| format!("{error:#}"))
}

/// What [`write_owners`] wrote.
pub fn read_owners(path: &Path) -> Result<Vec<u32>, String> {
    let bytes = virtual_fs::read_file(path);
    let bytes = bytes.map_err(|error| format!("{}: {error:#}", path.display()))?;
    let (owners, rest) = bytes.as_chunks::<4>();
    match rest {
        [] => Ok(owners.iter().map(|it| u32::from_le_bytes(*it)).collect()),
        _ => Err(format!("{} is not whole", path.display())),
    }
}

/// The stand-in in the asset `mesh`, with its owners in `owners`, as it is shown
/// without the objects `gone`. `None` when nothing is left. It reads files.
pub fn shown_without(
    mesh: &str,
    owners: &str,
    gone: &BTreeSet<u32>,
) -> Result<Option<StaticMeshComponent>, String> {
    let project = engine_state::get_project_path().ok_or("no project is open")?;
    let file = |asset| resolve_asset_path(Path::new(&project), asset);
    let whole = crate::mesh_files::load_mesh_asset_upload(&file(mesh))
        .ok_or_else(|| format!("{mesh} could not be read"))?;
    let owners = read_owners(&file(owners))?;
    if owners.len() * 3 != whole.geometry.indices.len() {
        return Err(format!("{mesh} has other objects than its list says"));
    }
    let left = without(whole, &owners, |owner| gone.contains(&owner));
    if left.geometry.indices.is_empty() {
        return Ok(None);
    }
    let content = content_id_for_bytes(&left.geometry);
    let slots = StaticMeshComponent::default().slots_over(&left.material_slots);
    Ok(Some(StaticMeshComponent {
        mesh_asset: MeshAssetPath::generated(content),
        geometry_key: MeshGeometryKey(content),
        material_slots: crate::components::StaticMeshMaterialSlots { slots },
        mesh_sections: left.sections,
        vertices: left.geometry.vertices.into(),
        indices: left.geometry.indices.into(),
        bounds_local: local_bounding_sphere_from_bounds(left.bounds),
        ..Default::default()
    }))
}

/// `mesh` without the triangles whose object `is_gone`. `owners` has the object
/// of each. What stood behind them is not in it, so where pieces were merged
/// into one surface it is open there.
pub fn without(
    mut mesh: MeshAssetUpload,
    owners: &[u32],
    is_gone: impl Fn(u32) -> bool,
) -> MeshAssetUpload {
    let mut indices = Vec::with_capacity(mesh.geometry.indices.len());
    for section in &mut mesh.sections {
        let first = section.first_index as usize / 3;
        let count = section.index_count as usize / 3;
        let triangles = &mesh.geometry.indices.as_chunks::<3>().0[first..first + count];
        section.first_index = indices.len() as u32;
        for (triangle, owner) in triangles.iter().zip(&owners[first..]) {
            if !is_gone(*owner) {
                indices.extend(triangle);
            }
        }
        section.index_count = indices.len() as u32 - section.first_index;
    }
    // The slots stay: what draws it is given a material for each.
    mesh.sections.retain(|section| section.index_count > 0);
    mesh.geometry.indices = indices;
    mesh.geometry = compact(&mesh.geometry);
    mesh.bounds = MeshLocalBounds::from_geometry(&mesh.geometry).unwrap_or(MeshLocalBounds::EMPTY);
    mesh
}
