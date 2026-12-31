//! A skinned mesh's levels of detail as the drawers read them.
//!
//! Each level the asset has is its own geometry, made once when the mesh
//! loads and shared by every component that draws it, as SceneDB's mesh pools
//! hold it once on the GPU. A component shows one level at a time; which one
//! follows how large the mesh is on the screen
//! (`MeshLod::screen_size_threshold`), so everything that draws, poses or
//! traces it works on that many vertices and knows of no levels.

use std::sync::{Arc, Mutex, PoisonError};

use helio_mesh_api::{MeshUpload, PackedVertex, SkinVertex};
use pulsar_scenedb::{Entity, World};
use skeletal_assets::skmesh::{MeshLod, SkeletalMeshAsset};

use super::SkeletalMeshComponent;
use crate::components::MeshGeometryKey;
use crate::mesh_cache::MeshSection;

/// A mesh shows a finer level from its threshold on, a coarser one only this
/// far under it, so that one at a threshold does not switch back and forth.
const COARSER: f32 = 0.9;

/// One level's geometry.
#[derive(Debug)]
pub(super) struct Level {
    /// Shown under this part of the view's height; the first has no limit.
    under: f32,
    vertices: Arc<[PackedVertex]>,
    indices: Arc<[u32]>,
    skin: Arc<[SkinVertex]>,
    morphs: Arc<[u32]>,
    sections: Vec<MeshSection>,
    /// SceneDB's keyed mesh pools use this identity to make the geometry
    /// resident exactly once per source mesh while poses change separately.
    key: MeshGeometryKey,
}

/// The levels of `asset`, the finest first.
pub(super) fn levels(asset: &SkeletalMeshAsset) -> Vec<Level> {
    let id = asset
        .id
        .to_string()
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u128, mix);
    let lods = asset.lods.iter().enumerate();
    lods.map(|(i, lod)| {
        let key = if i == 0 { id } else { mix(id, i as u8) };
        Level::new(lod, MeshGeometryKey(key.max(1)))
    })
    .collect()
}

fn mix(hash: u128, byte: u8) -> u128 {
    (hash ^ u128::from(byte)).wrapping_mul(0x0100_0000_01b3)
}

impl Level {
    fn new(lod: &MeshLod, key: MeshGeometryKey) -> Self {
        let vertices = lod.vertices.iter().map(|v| {
            let normal = glam::Vec3::from_array(v.normal).normalize_or_zero();
            PackedVertex::from_components(v.position, normal.to_array(), v.uv, [1.0, 0.0, 0.0], 1.0)
        });
        let mut geometry = MeshUpload {
            vertices: vertices.collect(),
            indices: lod.indices.clone(),
        };
        helio_mesh_api::mark_facets(&mut geometry);
        let skin = lod.vertices.iter().map(|v| SkinVertex {
            joints: v.joints.map(u32::from),
            weights: v.weights,
        });
        let sections = lod.sections.iter().map(|s| MeshSection {
            first_index: s.first_index,
            index_count: s.index_count,
            material_slot: s.material_slot,
        });
        Self {
            under: lod.screen_size_threshold,
            vertices: geometry.vertices.into(),
            indices: geometry.indices.into(),
            skin: skin.collect(),
            morphs: super::morphs::words(lod).into(),
            sections: sections.collect(),
            key,
        }
    }

    /// Its vertices, indices and sections.
    #[cfg(feature = "prepare")]
    pub(super) fn geometry(&self) -> (&[PackedVertex], &[u32], &[MeshSection]) {
        (&self.vertices, &self.indices, &self.sections)
    }
}

impl SkeletalMeshComponent {
    /// Show level `level` of the loaded mesh.
    pub(super) fn show_level(&mut self, level: usize) {
        let levels = self.levels.clone();
        let Some(shown) = levels.get(level) else {
            return;
        };
        self.level = level;
        self.vertices = shown.vertices.clone();
        self.indices = shown.indices.clone();
        self.skin_vertices = shown.skin.clone();
        self.morph_words = shown.morphs.clone();
        self.mesh_sections.clone_from(&shown.sections);
        self.geometry_key = shown.key;
    }

    /// The level of detail it shows, 0 the finest.
    pub fn level(&self) -> usize {
        self.level
    }

    /// The level for a mesh that spans `span` of the view's height.
    fn level_for(&self, span: f32) -> usize {
        let coarser = |i: usize, level: &Level| {
            let kept = if i > self.level { COARSER } else { 1.0 };
            span < level.under * kept
        };
        let levels = self.levels.iter().enumerate().skip(1);
        levels.take_while(|(i, level)| coarser(*i, level)).count()
    }

    /// The level for how large it was last drawn, if it shows another.
    pub(super) fn level_due(&self) -> Option<usize> {
        if self.levels.len() < 2 {
            return None;
        }
        let level = self.level_for(self.seen.size()?);
        (level != self.level).then_some(level)
    }
}

/// The skinned meshes of a world whose renderers drew them at a size that asks
/// for another level of detail.
#[derive(Default)]
struct LevelsDue(Mutex<Vec<Entity>>);

/// Give `meshes` the level of detail for how large they were last drawn, the
/// next time the scene is written ([`choose_skinned_levels`]).
#[cfg(any(feature = "gpu", test))]
pub(crate) fn ask_for_levels(world: &World, meshes: Vec<Entity>) {
    if !meshes.is_empty() {
        let due = world.extension::<LevelsDue>();
        let mut due = due.0.lock().unwrap_or_else(PoisonError::into_inner);
        due.extend(meshes);
    }
}

/// Every skinned mesh a renderer asked it for shows the level of detail for how
/// large it was last drawn. One nothing draws keeps its finest.
pub fn choose_skinned_levels(world: &mut World) {
    let due = world.extension::<LevelsDue>();
    let due = std::mem::take(&mut *due.0.lock().unwrap_or_else(PoisonError::into_inner));
    for entity in due {
        let mesh = world.get::<SkeletalMeshComponent>(entity);
        if let Some(level) = mesh.and_then(SkeletalMeshComponent::level_due)
            && let Some(mut mesh) = world.get_mut::<SkeletalMeshComponent>(entity)
        {
            mesh.show_level(level);
        }
    }
}

/// Runs [`choose_skinned_levels`] with the scene.
#[derive(Default)]
pub struct SkinnedLevels;

impl SkinnedLevels {
    pub const NAME: &'static str = "pulsar.meshes.skinned_levels";
}

impl pulsar_scenedb::Subsystem for SkinnedLevels {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    #[cfg(feature = "gpu")]
    fn simulate_a(&mut self, world: &mut World, _witness: &pulsar_scenedb::gpu::SimulateA) {
        choose_skinned_levels(world);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A mesh with a level for each threshold, that shows the finest.
    pub(crate) fn mesh(thresholds: &[f32]) -> SkeletalMeshComponent {
        let mut asset = SkeletalMeshAsset::new(None);
        asset.lods = thresholds
            .iter()
            .enumerate()
            .map(|(i, &screen_size_threshold)| MeshLod {
                screen_size_threshold,
                vertices: vec![Default::default(); 9 - i],
                indices: vec![0, 1, 2],
                sections: Vec::new(),
                morphs: Vec::new(),
            })
            .collect();
        let mut mesh = SkeletalMeshComponent::default();
        mesh.levels = levels(&asset).into();
        mesh.show_level(0);
        mesh
    }

    #[test]
    fn a_mesh_shows_the_level_for_its_size_and_does_not_flicker_at_a_threshold() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, mesh(&[1.0, 0.5, 0.2]));
        let mut level_at = |span: f32| {
            let seen = &world.get::<SkeletalMeshComponent>(entity).unwrap().seen;
            seen.forget();
            seen.note(span, true);
            ask_for_levels(&world, vec![entity]);
            choose_skinned_levels(&mut world);
            let mesh = world.get::<SkeletalMeshComponent>(entity).unwrap();
            assert_eq!(mesh.vertices.len(), 9 - mesh.level());
            mesh.level()
        };
        assert_eq!(level_at(2.0), 0);
        assert_eq!(level_at(0.49), 0, "just under: not yet");
        assert_eq!(level_at(0.4), 1);
        assert_eq!(level_at(0.49), 1, "and not back");
        assert_eq!(level_at(0.51), 0);
        assert_eq!(level_at(0.01), 2);
        assert_eq!(level_at(0.3), 1);
    }

    #[test]
    fn every_level_is_other_geometry_and_the_same_for_every_mesh() {
        let (mut a, b) = (mesh(&[1.0, 0.5]), mesh(&[1.0, 0.5]));
        let finest = a.geometry_key;
        a.show_level(1);
        assert_ne!(a.geometry_key, finest);
        assert_ne!(b.geometry_key, MeshGeometryKey::NONE);
    }
}
