//! What the Problems panel says about authored LOD levels that cannot be
//! drawn: a level mesh whose materials are not the base mesh's and whose
//! number of sections differs keeps the base mesh on screen.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use pulsar_findings::{Category, Finding, Severity};
use pulsar_scene_model::attachments::{ComponentOwner, enabled_components_of};
use pulsar_scenedb::{AssetId, ChangeCursor, ChangeRead, ComponentChange, World};

use crate::authored_lod::{LevelSections, LodDraw, LodLevels, asset_id};
use crate::components::{LODComponent, StaticMeshComponent, StaticMeshDraw};

/// One renderer's findings about its LOD levels, checked when a level mesh
/// becomes resident or a LOD or mesh component changes.
pub(crate) struct LodFindings {
    source: String,
    published: Vec<Finding>,
    levels: Arc<LodLevels>,
    generation: u64,
    cursors: Option<(ChangeCursor, ChangeCursor, ChangeCursor)>,
    changes: Vec<ComponentChange>,
}

impl Default for LodFindings {
    fn default() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self {
            source: format!("Mesh LOD#{}", NEXT.fetch_add(1, Ordering::Relaxed)),
            published: Vec::new(),
            levels: Arc::default(),
            generation: 0,
            cursors: None,
            changes: Vec::new(),
        }
    }
}

impl Drop for LodFindings {
    fn drop(&mut self) {
        pulsar_findings::publish(&self.source, Vec::new());
    }
}

impl LodFindings {
    /// Report on the levels `levels` collects.
    pub(crate) fn watch(&mut self, levels: Arc<LodLevels>) {
        self.levels = levels;
        self.generation = 0;
    }

    pub(crate) fn update(&mut self, world: &World) {
        let changed = self.components_changed(world);
        let generation = self.levels.generation();
        // No level was drawn yet: nothing to check.
        if generation == 0 || (!changed && generation == self.generation) {
            return;
        }
        self.generation = generation;
        let found = findings(world, &self.levels.get());
        if found != self.published {
            pulsar_findings::publish(&self.source, found.clone());
            self.published = found;
        }
    }

    fn components_changed(&mut self, world: &World) -> bool {
        let Some((lods, meshes, owners)) = &mut self.cursors else {
            self.cursors = Some((
                world.open_change_cursor::<LODComponent>(),
                world.open_change_cursor::<StaticMeshComponent>(),
                world.open_change_cursor::<ComponentOwner>(),
            ));
            return true;
        };
        self.changes.clear();
        let reads = [
            world.read_changes(lods, &mut self.changes),
            world.read_changes(meshes, &mut self.changes),
            world.read_changes(owners, &mut self.changes),
        ];
        !self.changes.is_empty()
            || reads
                .iter()
                .any(|read| matches!(read, ChangeRead::Overflowed))
    }
}

fn file_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map_or_else(|| "mesh".to_owned(), |n| n.to_string_lossy().into_owned())
}

/// One finding for each pair of a base mesh and a level that cannot be drawn
/// over it.
fn findings(world: &World, levels: &HashMap<AssetId, Arc<LevelSections>>) -> Vec<Finding> {
    let mut found = BTreeMap::new();
    for (_, (lod, owner)) in world.query::<(&LODComponent, &ComponentOwner)>() {
        if !owner.is_enabled() {
            continue;
        }
        for (_, mesh) in enabled_components_of::<StaticMeshComponent>(world, owner.entity()) {
            // Virtual geometry takes over from authored levels.
            if mesh.virtual_geometry {
                continue;
            }
            let base: Vec<u32> = StaticMeshDraw::of(mesh)
                .sections
                .iter()
                .map(|section| section.material_key)
                .collect();
            // A mesh that is not loaded yet has no sections to compare.
            if base.is_empty() {
                continue;
            }
            for (level, row) in lod.lod_levels.iter().zip(&lod.gpu_levels) {
                let Some(sections) = levels.get(&asset_id(row.mesh_asset)) else {
                    continue;
                };
                if sections.draw(&base) != LodDraw::Base {
                    continue;
                }
                let base_path = mesh.mesh_asset.as_str();
                let level_path = level.mesh_asset.as_str();
                let key = format!("level:{base_path}:{level_path}");
                let base_materials: Vec<&str> = mesh
                    .material_slots
                    .slots
                    .iter()
                    .map(|slot| slot.name.as_str())
                    .collect();
                let finding = Finding::new(
                    key.clone(),
                    Category::Project,
                    Severity::Warning,
                    "LOD level not drawn: its materials do not match the mesh's",
                )
                .detail(format!(
                    "{} has the materials [{}], the mesh has [{}]. A level is drawn when each of \
                     its materials has the name of one of the mesh's, or when both have as many \
                     sections. The mesh is drawn at this distance instead: export the level with \
                     the mesh's material names.",
                    file_name(level_path),
                    sections.materials.join(", "),
                    base_materials.join(", "),
                ))
                .subject(file_name(base_path));
                found.insert(key, finding);
            }
        }
    }
    found.into_values().collect()
}
