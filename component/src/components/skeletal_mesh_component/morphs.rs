//! The morph targets of a skinned mesh (`skeletal_assets::morph`): what sets
//! their weights, and their vertices as the skin cache reads them.
//!
//! A target's weight is what [`SkeletalMeshComponent::set_morph_target`] says,
//! else the curve with its name that came with the pose, else 0. Weights go to
//! the GPU with the palette of the frame that shows them; the vertices are in
//! the meshes' pool once for each level of detail.
//!
//! How others do it: another engine adds the targets at work into a buffer of
//! every vertex in a pass before the skin pass, with atomics, since a target
//! names the vertices it moves. Here a vertex names the targets that move it,
//! so the skin pass adds them up itself, and exactly.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use helio_component::skinning::PoseCurves;
use pulsar_scenedb::{Entity, Mut, World};
use skeletal_assets::morph::{MORPH_STILL, weights_of};
use skeletal_assets::skmesh::MeshLod;

use super::SkeletalMeshComponent;

/// Words of one entry of [`words`].
const ENTRY: usize = 5;

/// What sets the weights of a mesh's morph targets, and the weights.
#[derive(Clone, Debug, Default)]
pub(super) struct Morphs {
    /// Set on this mesh, by name: they win over the pose's.
    own: BTreeMap<String, f32>,
    /// A number for `own`, 0 for none.
    key: u64,
    /// The named curves of the pose shown.
    pub(super) curves: PoseCurves,
    /// Of each target of the loaded mesh; empty while all are 0.
    pub(super) weights: Vec<f32>,
}

impl SkeletalMeshComponent {
    /// The names of the loaded mesh's morph targets.
    pub fn morph_targets(&self) -> &[String] {
        let mesh = self.loaded_mesh.as_ref();
        mesh.map_or(&[], |mesh| &mesh.morph_targets)
    }

    /// The weight morph target `name` is shown with now, 0 for one the mesh
    /// does not have.
    pub fn morph_target(&self, name: &str) -> f32 {
        let at = self.morph_targets().iter().position(|n| n == name);
        let weight = at.and_then(|at| self.morphs.weights.get(at));
        weight.copied().unwrap_or(0.0)
    }

    /// Hold morph target `name` at `weight` whatever the animation says, or
    /// with `None` leave it to the animation again. A name the mesh does not
    /// have waits for a mesh that does.
    pub fn set_morph_target(&mut self, name: &str, weight: Option<f32>) {
        match weight.filter(|weight| weight.is_finite()) {
            Some(weight) => self.morphs.own.insert(name.to_string(), weight),
            None => self.morphs.own.remove(name),
        };
        self.reshape();
    }

    /// Leave every morph target to the animation.
    pub fn clear_morph_targets(&mut self) {
        self.morphs.own.clear();
        self.reshape();
    }

    /// The weight of each of [`Self::morph_targets`]; empty while all are 0.
    pub fn morph_weights(&self) -> &[f32] {
        &self.morphs.weights
    }

    /// A number for the weights set on this mesh, 0 without any: meshes with
    /// another look other in the same shared pose.
    pub(crate) fn morph_key(&self) -> u64 {
        self.morphs.key
    }

    /// What is set on it changed.
    fn reshape(&mut self) {
        let own = &self.morphs.own;
        self.morphs.key = if own.is_empty() {
            0
        } else {
            let mut hash = rustc_hash::FxHasher::default();
            for (name, weight) in own {
                (name, weight.to_bits()).hash(&mut hash);
            }
            hash.finish().max(1)
        };
        let weights = self.weights_with(&self.morphs.curves);
        // The room it may need until it is posed again.
        let bounds = self.skin_bounds.posed(&self.bone_palette, &weights);
        if let Some(bounds) =
            bounds.and_then(|new| super::shared_pose::around(self.bounds_local, new))
        {
            self.bounds_local = bounds;
        }
        self.morphs.weights = weights;
    }

    /// The weights a pose with `curves` gives.
    pub(super) fn weights_with(&self, curves: &BTreeMap<String, f32>) -> Vec<f32> {
        let own = &self.morphs.own;
        let mesh = self.loaded_mesh.as_ref();
        let Some(mesh) = mesh.filter(|_| !own.is_empty() || !curves.is_empty()) else {
            return Vec::new();
        };
        let set = |name: &str| own.get(name).or_else(|| curves.get(name)).copied();
        let weights = weights_of(mesh, |name| set(name).unwrap_or(0.0));
        if weights.iter().all(|weight| weight.abs() < MORPH_STILL) {
            return Vec::new();
        }
        weights
    }
}

/// The meshes' script methods.
#[pulsar_scenedb::component_methods]
impl SkeletalMeshComponent {
    /// Hold a morph target of the mesh (a shape of its face, for one) at
    /// `weight`, whatever the animation says: 0 is the mesh as it is, 1 the
    /// whole shape.
    #[world_method(category = "Morph Targets")]
    pub fn hold_morph_target(
        world: &mut World,
        entity: Entity,
        name: String,
        weight: f32,
    ) -> Result<(), String> {
        let mut mesh = shown(world, entity)?;
        mesh.set_morph_target(&name, Some(weight));
        Ok(())
    }

    /// Leave a morph target to the animation again; with no name, all of them.
    #[world_method(category = "Morph Targets")]
    pub fn release_morph_target(
        world: &mut World,
        entity: Entity,
        name: String,
    ) -> Result<(), String> {
        let mut mesh = shown(world, entity)?;
        if name.is_empty() {
            mesh.clear_morph_targets();
        } else {
            mesh.set_morph_target(&name, None);
        }
        Ok(())
    }

    /// The weight a morph target is shown with now; 0 where the mesh has none
    /// of the name.
    #[world_method(category = "Morph Targets")]
    pub fn morph_target_weight(world: &World, entity: Entity, name: String) -> Result<f64, String> {
        let mesh = world.get::<SkeletalMeshComponent>(entity);
        let mesh = mesh.ok_or(NO_MESH)?;
        Ok(f64::from(mesh.morph_target(&name)))
    }
}

const NO_MESH: &str = "the object has no skeletal mesh";

fn shown(world: &mut World, entity: Entity) -> Result<Mut<'_, SkeletalMeshComponent>, String> {
    let mesh = world.get_mut::<SkeletalMeshComponent>(entity);
    mesh.ok_or_else(|| NO_MESH.to_string())
}

/// The morph targets of `lod` for the skin pass (`morphed` in
/// `skin_cache.wgsl`): where the entries of each vertex begin, and where the
/// last end, then the entries. One is the target, what it adds to the position
/// and, packed, half of what it adds to the normal. Empty without any.
pub(super) fn words(lod: &MeshLod) -> Vec<u32> {
    let vertices = lod.vertices.len();
    let moved = || {
        let targets = (0u32..).zip(&lod.morphs);
        targets
            .flat_map(|(target, deltas)| deltas.iter().map(move |delta| (target, delta)))
            .filter(|(_, delta)| (delta.vertex as usize) < vertices)
    };
    let count = moved().count();
    if count == 0 {
        return Vec::new();
    }
    // Where each vertex begins, counted one place on.
    let mut words = vec![0u32; vertices + 1 + count * ENTRY];
    for (_, delta) in moved() {
        words[delta.vertex as usize + 1] += ENTRY as u32;
    }
    words[0] = vertices as u32 + 1;
    for vertex in 0..vertices {
        words[vertex + 1] += words[vertex];
    }
    let mut next = words[..vertices].to_vec();
    for (target, delta) in moved() {
        let at = &mut next[delta.vertex as usize];
        let [x, y, z] = delta.position.map(f32::to_bits);
        let entry = [target, x, y, z, half_normal(delta.normal)];
        words[*at as usize..*at as usize + ENTRY].copy_from_slice(&entry);
        *at += ENTRY as u32;
    }
    words
}

/// Half of `normal` (a difference of two unit vectors, so at most 2 long), as
/// three signed numbers of 10 bits.
fn half_normal(normal: [f32; 3]) -> u32 {
    let part = |v: f32| (((v * 0.5).clamp(-1.0, 1.0) * 511.0).round() as i32 as u32) & 1023;
    part(normal[0]) | part(normal[1]) << 10 | part(normal[2]) << 20
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeletal_assets::morph::MorphDelta;
    use skeletal_assets::skmesh::SkeletalMeshAsset;
    use std::sync::Arc;

    #[test]
    fn a_vertex_names_the_targets_that_move_it() {
        let delta = |vertex, x| MorphDelta {
            vertex,
            position: [x, 0.0, 0.0],
            normal: [0.0, 2.0, -1.0],
        };
        let lod = MeshLod {
            vertices: vec![Default::default(); 3],
            morphs: vec![
                vec![delta(2, 1.0)],
                vec![],
                vec![delta(0, 2.0), delta(2, 3.0)],
            ],
            ..Default::default()
        };
        let words = words(&lod);
        assert_eq!(words[..4], [4, 9, 9, 19]);
        let entry = |at: usize| (words[at], f32::from_bits(words[at + 1]));
        assert_eq!(
            [entry(4), entry(9), entry(14)],
            [(2, 2.0), (0, 1.0), (2, 3.0)]
        );
        // y is all of 511, z is -256 of 1024.
        assert_eq!(words[8], 511 << 10 | 768 << 20);
        assert!(super::words(&MeshLod::default()).is_empty());
    }

    /// By the script methods.
    #[test]
    fn a_script_holds_a_target_and_lets_it_go() {
        type Mesh = SkeletalMeshComponent;
        let mut world = World::new();
        let entity = world.spawn();
        assert!(Mesh::hold_morph_target(&mut world, entity, "smile".into(), 1.0).is_err());
        let mut asset = SkeletalMeshAsset::new(None);
        asset.morph_targets = vec!["smile".into(), "blink".into()];
        world.insert(
            entity,
            Mesh {
                loaded_mesh: Some(Arc::new(asset)),
                ..Default::default()
            },
        );
        let weight = |world: &World, name: &str| {
            Mesh::morph_target_weight(world, entity, name.into()).unwrap()
        };
        for name in ["smile", "blink"] {
            Mesh::hold_morph_target(&mut world, entity, name.into(), 0.5).unwrap();
            assert_eq!(weight(&world, name), 0.5);
        }
        Mesh::release_morph_target(&mut world, entity, "smile".into()).unwrap();
        let both = |world: &World| (weight(world, "smile"), weight(world, "blink"));
        assert_eq!(both(&world), (0.0, 0.5));
        Mesh::release_morph_target(&mut world, entity, String::new()).unwrap();
        assert_eq!(both(&world), (0.0, 0.0));
    }

    #[test]
    fn what_is_set_wins_over_the_curve_and_the_curve_comes_back() {
        let mut asset = SkeletalMeshAsset::new(None);
        asset.morph_targets = vec!["smile".into(), "blink".into()];
        let mut mesh = SkeletalMeshComponent {
            loaded_mesh: Some(Arc::new(asset)),
            ..Default::default()
        };
        assert!(mesh.morph_weights().is_empty());
        let curves = |smile: f32| -> PoseCurves {
            let curves = [("smile", smile), ("speed", 3.0)];
            Arc::new(curves.map(|(name, v)| (name.to_string(), v)).into())
        };
        let bones: Arc<[String]> = Arc::default();
        mesh.show_pose_with(bones.clone(), Vec::new(), curves(0.5));
        assert_eq!(mesh.morph_weights(), [0.5, 0.0]);
        mesh.set_morph_target("smile", Some(0.25));
        mesh.set_morph_target("blink", Some(1.0));
        mesh.set_morph_target("wink", Some(1.0));
        assert_eq!(mesh.morph_weights(), [0.25, 1.0]);
        assert_ne!(mesh.morph_key(), 0);
        mesh.show_pose_with(bones.clone(), Vec::new(), curves(0.75));
        assert_eq!(mesh.morph_target("smile"), 0.25);
        // A rig's bones leave the face as it is.
        mesh.show_pose(bones.clone(), Vec::new());
        mesh.clear_morph_targets();
        assert_eq!((mesh.morph_target("smile"), mesh.morph_key()), (0.75, 0));
        mesh.show_pose_with(bones, Vec::new(), PoseCurves::default());
        assert!(mesh.morph_weights().is_empty());
    }
}
