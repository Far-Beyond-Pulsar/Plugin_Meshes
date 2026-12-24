//! What a static mesh instance uploads for drawing (Pulsar-Native#1035,
//! Phase 2).
//!
//! [`StaticMeshComponent`] mirrors its geometry itself (the content-interned
//! `builtin_mesh_vertex`/`builtin_mesh_index` pools). Everything else a
//! renderer needs to draw the instance is derived here from the authored
//! value, as a second GPU registration on the component: the local bounds,
//! the movable and virtual-geometry flags, the content id of its full
//! geometry (its virtual-geometry asset's identity on the GPU, whether the
//! instance shows that geometry or its fallback), and one [`MeshSectionDraw`]
//! per material section with
//! the section's resolved material. SceneDB runs it on every insert,
//! guarded write, removal, despawn and mirror replay of the component, so the
//! rows always describe the current value; nothing calls it.
//!
//! The rows describe the instance alone. Placement (the owner object's
//! transform and visibility) and the instance's enabled state are separate
//! rows on other entities; the renderer's scene join combines them on the
//! GPU each frame they change.
//!
//! Each section names its material slot; the slot's row of the materials'
//! table is the mesh entity's [`crate::mesh_materials::MeshMaterialRows`],
//! which the scene join reads. Nothing of a material is here, so assigning
//! or reloading one rewrites no mesh row. Nothing here reads a file.

use pulsar_scenedb::gpu::GpuMirrorHandle;
use pulsar_scenedb_derive::SceneStore;

use super::StaticMeshComponent;
use crate::mesh_cache::MeshSection;

/// Pool of every instance's [`MeshSectionDraw`]s; its handle table is
/// `static_mesh_draw_sections::handles`, keyed by the instance entity.
pub const MESH_SECTIONS_BUFFER: &str = "static_mesh_draw_sections";
/// Per instance: local bounding sphere, `[center.xyz, radius]`.
pub const MESH_BOUNDS_BUFFER: &str = "static_mesh_draw_bounds";
/// Per instance: object-row flags (`helio_mesh_api::INSTANCE_FLAG_MOVABLE`).
pub const MESH_FLAGS_BUFFER: &str = "static_mesh_draw_flags";
/// Per instance: the content id of the mesh's full geometry as four `u32`
/// words (low first), the identity of its virtual-geometry asset
/// (`vg_asset_ready` rows are keyed by it); zero for no geometry.
pub const MESH_VG_ASSET_BUFFER: &str = "static_mesh_draw_vg_asset";
/// Each instance's impostor key, four `u32` words, zero for none.
pub const MESH_IMPOSTOR_BUFFER: &str = "static_mesh_draw_impostor";

/// One drawable section of a mesh instance: an index range of the mesh's
/// own indices and the material slot it draws with.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshSectionDraw {
    /// First index of the section, relative to the mesh's index range.
    pub first_index: u32,
    pub index_count: u32,
    /// The mesh's material slot (an index of its
    /// [`crate::mesh_materials::MeshMaterialRows`]).
    pub material_slot: u32,
    /// The slot's [`material_key`]: what an authored LOD level's sections are
    /// matched to the mesh's by; 0 for none.
    pub material_key: u32,
    /// The section's own local bounding sphere (a tile, [`crate::mesh_tiling`]);
    /// a zero radius means the instance's.
    pub bounds: [f32; 4],
}

// SAFETY: `#[repr(C)]`, four `u32`s and four `f32`s, no padding.
unsafe impl pulsar_scenedb::page::Pod for MeshSectionDraw {}

impl From<&MeshSection> for MeshSectionDraw {
    /// The section with its own material slot, bounded by its instance.
    fn from(section: &MeshSection) -> Self {
        Self {
            first_index: section.first_index,
            index_count: section.index_count,
            material_slot: section.material_slot,
            material_key: 0,
            bounds: [0.0; 4],
        }
    }
}

/// A material slot's identity across the files of one mesh (its authored LOD
/// levels): a hash of the slot's name, the source material's. 0 for none.
pub fn material_key(name: &str) -> u32 {
    if name.is_empty() {
        return 0;
    }
    let hash = name.bytes().fold(0x811c_9dc5_u32, |hash, byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    });
    hash.max(1)
}

/// The derived per-instance draw data; see the module doc.
#[derive(SceneStore, Clone, Debug)]
pub struct StaticMeshDraw {
    #[gpu(buffer = "static_mesh_draw_bounds")]
    pub bounds_local: [f32; 4],
    #[gpu(buffer = "static_mesh_draw_flags")]
    pub flags: u32,
    #[gpu(buffer = "static_mesh_draw_vg_asset")]
    pub vg_asset: [u32; 4],
    /// The mesh's [`crate::impostor_host::impostor_key`] (low word first),
    /// zero when it has no impostor.
    #[gpu(buffer = "static_mesh_draw_impostor")]
    pub impostor: [u32; 4],
    #[gpu(buffer = "static_mesh_draw_sections")]
    pub sections: Vec<MeshSectionDraw>,
}

/// An instance's cut-away box, a derived row of its own (a skinned mesh, which
/// writes [`StaticMeshDraw`] too, has none).
#[derive(SceneStore, Clone, Copy, Debug)]
pub struct StaticMeshCut {
    /// `helio_mesh_api::MeshCutAway`'s words.
    #[gpu(buffer = "static_mesh_draw_cut_away")]
    pub cut_away: [u32; 8],
}

impl StaticMeshCut {
    /// The box `mesh` cuts away; zero (nothing) while it is not cut away.
    pub fn of(mesh: &StaticMeshComponent) -> Self {
        let cut = if mesh.cut_away {
            helio_mesh_api::MeshCutAway {
                center: mesh.cut_away_center,
                half_extent: mesh.cut_away_size.map(|size| size * 0.5),
                ..Default::default()
            }
        } else {
            helio_mesh_api::MeshCutAway::default()
        };
        Self {
            cut_away: bytemuck::cast(cut),
        }
    }
}

/// A 128-bit identity as a GPU row holds it: four words, low first.
pub(crate) fn key_words(key: u128) -> [u32; 4] {
    std::array::from_fn(|word| (key >> (32 * word)) as u32)
}

impl StaticMeshDraw {
    /// The draw data for `mesh`: each section with its slot's material row.
    pub fn of(mesh: &StaticMeshComponent) -> Self {
        let sections: Vec<MeshSection> = if !mesh.mesh_sections.is_empty() {
            mesh.mesh_sections.clone()
        } else if mesh.indices.is_empty() {
            Vec::new()
        } else {
            vec![MeshSection {
                first_index: 0,
                index_count: mesh.indices.len() as u32,
                material_slot: 0,
            }]
        };
        // The tiles of the geometry shown now (a fallback's is another key).
        let tiles = crate::mesh_tiling::bounds(mesh.geometry_key.0)
            .filter(|tiles| tiles.spheres.len() == sections.len());
        let sections = sections
            .iter()
            .enumerate()
            .map(|(index, section)| MeshSectionDraw {
                material_key: mesh
                    .material_slots
                    .slots
                    .get(section.material_slot as usize)
                    .map_or(0, |slot| material_key(&slot.name)),
                bounds: tiles
                    .as_ref()
                    .map_or([0.0; 4], |tiles| tiles.spheres[index]),
                ..section.into()
            })
            .collect();
        let mut flags = 0;
        if helio::Movability::from(mesh.movability).can_move() {
            flags |= helio_mesh_api::INSTANCE_FLAG_MOVABLE;
        }
        if mesh.virtual_geometry {
            flags |= helio_mesh_api::INSTANCE_FLAG_VIRTUAL_GEOMETRY;
        }
        let impostor = crate::impostor_host::impostor_key(mesh);
        if impostor.is_some() {
            flags |= helio_mesh_api::INSTANCE_FLAG_IMPOSTOR;
        }
        if tiles.is_some_and(|tiles| !tiles.occlusion_test) {
            flags |= helio_mesh_api::INSTANCE_FLAG_NO_OCCLUSION;
        }
        if !mesh.receives_decals {
            flags |= helio_mesh_api::INSTANCE_FLAG_NO_DECALS;
        }
        if mesh.cut_away {
            flags |= helio_mesh_api::INSTANCE_FLAG_CUT_AWAY;
            // The drawers that cut test no virtual geometry cluster or
            // impostor ray against the box: the instance draws classically.
            flags &= !(helio_mesh_api::INSTANCE_FLAG_VIRTUAL_GEOMETRY
                | helio_mesh_api::INSTANCE_FLAG_IMPOSTOR);
        }
        let key = mesh.source_key().0;
        Self {
            bounds_local: mesh.bounds_local,
            flags,
            vg_asset: key_words(key),
            impostor: key_words(impostor.unwrap_or(0)),
            sections,
        }
    }
}

fn static_mesh_draw_dispatch(
    mirror: &GpuMirrorHandle,
    row: u32,
    data: *const (),
    is_new_insert: bool,
) {
    // SAFETY: SceneDB reaches this only through `StaticMeshComponent`'s own
    // `ComponentId`, with a pointer to a live `StaticMeshComponent`.
    let mesh = unsafe { &*(data as *const StaticMeshComponent) };
    let draw = StaticMeshDraw::of(mesh);
    pulsar_scenedb::gpu::write_derived_row(mirror, row, &draw, is_new_insert);
}

fn static_mesh_cut_dispatch(
    mirror: &GpuMirrorHandle,
    row: u32,
    data: *const (),
    is_new_insert: bool,
) {
    // SAFETY: as `static_mesh_draw_dispatch`.
    let mesh = unsafe { &*(data as *const StaticMeshComponent) };
    let cut = StaticMeshCut::of(mesh);
    pulsar_scenedb::gpu::write_derived_row(mirror, row, &cut, is_new_insert);
}

fn static_mesh_cut_clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<StaticMeshCut>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<StaticMeshComponent>,
        dispatch: static_mesh_cut_dispatch,
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<StaticMeshComponent>,
        clear: static_mesh_cut_clear,
    }
}

fn static_mesh_draw_clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<StaticMeshDraw>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<StaticMeshComponent>,
        dispatch: static_mesh_draw_dispatch,
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<StaticMeshComponent>,
        clear: static_mesh_draw_clear,
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_slot_inherits_the_mesh_default_until_it_assigns_its_own() {
        let mut slot = crate::components::StaticMeshMaterialSlot {
            mesh_default_material: "materials/Default.mat".into(),
            ..Default::default()
        };
        assert_eq!(slot.effective_material_asset(), "materials/Default.mat");
        slot.material_asset = "materials/Mine.mat".into();
        assert_eq!(slot.effective_material_asset(), "materials/Mine.mat");
        slot.material_asset = "  ".into();
        assert_eq!(slot.effective_material_asset(), "materials/Default.mat");
    }

    /// A mesh takes decals unless it says otherwise, a saved level's that never says it included.
    #[test]
    fn a_mesh_that_takes_no_decals_says_so_on_its_rows() {
        use super::StaticMeshDraw;
        use crate::components::StaticMeshComponent;

        let no_decals = helio_mesh_api::INSTANCE_FLAG_NO_DECALS;
        let mut mesh = StaticMeshComponent::default();
        assert_eq!(StaticMeshDraw::of(&mesh).flags & no_decals, 0);
        let saved: StaticMeshComponent =
            serde_json::from_value(serde_json::json!({ "mesh_asset": "rock.mesh" })).unwrap();
        assert!(saved.receives_decals);
        mesh.receives_decals = false;
        assert_eq!(StaticMeshDraw::of(&mesh).flags & no_decals, no_decals);
    }

    /// A cut-away mesh (Pulsar-Native#2464) draws classically with the flag the
    /// drawers cut by, its box in the mesh's own space; the script methods move
    /// and clear the box without leaving the cut batch.
    #[test]
    fn a_cut_away_mesh_draws_classically_with_its_box() {
        use super::{StaticMeshCut, StaticMeshDraw};
        use crate::components::{MeshGeometryKey, StaticMeshComponent};

        let cut_flag = helio_mesh_api::INSTANCE_FLAG_CUT_AWAY;
        let cut_box = |mesh: &StaticMeshComponent| -> helio_mesh_api::MeshCutAway {
            bytemuck::cast(StaticMeshCut::of(mesh).cut_away)
        };
        let far =
            helio_mesh_api::INSTANCE_FLAG_VIRTUAL_GEOMETRY | helio_mesh_api::INSTANCE_FLAG_IMPOSTOR;
        let mut mesh = StaticMeshComponent {
            virtual_geometry: true,
            impostor: true,
            geometry_key: MeshGeometryKey(7),
            vertices: vec![helio_mesh_api::PackedVertex::default(); 3].into(),
            indices: vec![0, 1, 2].into(),
            cut_away_center: [1.0, 2.0, 3.0],
            cut_away_size: [4.0, 6.0, 8.0],
            ..Default::default()
        };
        // Off (the default): a box alone changes nothing.
        assert_eq!(StaticMeshDraw::of(&mesh).flags & (cut_flag | far), far);
        assert_eq!(cut_box(&mesh), Default::default());
        assert_eq!(crate::virtual_geometry_host::wanted_content(&mesh), Some(7));
        assert!(crate::impostor_host::impostor_key(&mesh).is_some());

        mesh.cut_away = true;
        assert_eq!(StaticMeshDraw::of(&mesh).flags & (cut_flag | far), cut_flag);
        assert_eq!(
            cut_box(&mesh),
            helio_mesh_api::MeshCutAway {
                center: [1.0, 2.0, 3.0],
                half_extent: [2.0, 3.0, 4.0],
                ..Default::default()
            }
        );
        assert_eq!(crate::virtual_geometry_host::wanted_content(&mesh), None);
        assert!(crate::impostor_host::impostor_key(&mesh).is_none());

        let mut world = pulsar_scenedb::World::new();
        let entity = world.spawn();
        world.insert(entity, StaticMeshComponent::default());
        StaticMeshComponent::set_cut_away(&mut world, entity, [0.0, 1.0, 0.0], [2.0; 3]).unwrap();
        let set = world.get::<StaticMeshComponent>(entity).unwrap();
        assert!(set.cut_away);
        assert_eq!(cut_box(set).half_extent, [1.0; 3]);
        StaticMeshComponent::clear_cut_away(&mut world, entity).unwrap();
        let cleared = world.get::<StaticMeshComponent>(entity).unwrap();
        assert!(cleared.cut_away, "it stays in the cut batch");
        assert_eq!(cut_box(cleared).half_extent, [0.0; 3]);
    }
}
