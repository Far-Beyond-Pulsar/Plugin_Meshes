//! A skinned mesh that shows one pose together with others
//! (`helio_component::skinning::SharedPose`).
//!
//! The mesh component is not written while it does: every character would hold
//! a palette of its own. What it shows is a small component beside
//! it, [`ShownShared`], and what a mesh makes of a shared pose is made once
//! for all that show it: the joint palette and its bounds here, the skinned
//! vertices in the skin cache (`crate::skin_cache`).

use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock, Weak};

use helio_component::skinning::{OwnPose, PoseCurves, SharedPose};
use pulsar_scenedb::{Entity, World};
use rayon::prelude::*;
use skeletal_assets::skmesh::SkeletalMeshAsset;

use super::SkeletalMeshComponent;

/// On a skinned mesh: the pose it shows with others.
#[derive(Clone, Debug)]
pub struct ShownShared(pub Arc<SharedPose>);

/// A shared pose on one mesh.
#[derive(Debug)]
pub struct SharedPalette {
    /// One matrix per joint.
    pub joints: Vec<[[f32; 4]; 4]>,
    /// Of each morph target; empty while all are 0.
    pub weights: Vec<f32>,
    /// The sphere around the mesh in this pose.
    bounds: Option<[f32; 4]>,
}

/// The palettes of a world's shared poses.
#[derive(Default)]
struct Palettes(RwLock<HashMap<PaletteKey, Kept>>);

/// The mesh asset, the pose, and the morph targets set on the mesh.
type PaletteKey = (usize, u64, u64);

fn palette_key(
    asset: &Arc<SkeletalMeshAsset>,
    mesh: &SkeletalMeshComponent,
    pose: &SharedPose,
) -> PaletteKey {
    (Arc::as_ptr(asset) as usize, pose.id(), mesh.morph_key())
}

struct Kept {
    palette: Arc<SharedPalette>,
    pose: Weak<SharedPose>,
    /// Held, so that no other asset gets the address it is found by.
    _mesh: Arc<SkeletalMeshAsset>,
}

/// Palettes held when those whose pose is gone are dropped the first time.
const SWEEP_FROM: usize = 256;

/// `pose` on `mesh`: made when it is first asked for. `None` until the mesh
/// has loaded.
pub fn shared_palette(
    world: &World,
    mesh: &SkeletalMeshComponent,
    pose: &Arc<SharedPose>,
) -> Option<Arc<SharedPalette>> {
    world.extension::<Palettes>().of(mesh, pose)
}

impl Palettes {
    fn of(
        &self,
        mesh: &SkeletalMeshComponent,
        pose: &Arc<SharedPose>,
    ) -> Option<Arc<SharedPalette>> {
        let asset = mesh.loaded_mesh.as_ref()?;
        let key = palette_key(asset, mesh, pose);
        {
            let palettes = self.0.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(kept) = palettes.get(&key) {
                return Some(kept.palette.clone());
            }
        }
        let joints = mesh.palette_of(&mesh.joint_bones(&pose.bones), &pose.pose);
        let weights = mesh.weights_with(&pose.curves);
        let palette = Arc::new(SharedPalette {
            bounds: mesh.skin_bounds.posed(&joints, &weights),
            joints,
            weights,
        });
        let mut palettes = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if palettes.len() >= SWEEP_FROM && palettes.len().is_power_of_two() {
            palettes.retain(|_, kept| kept.pose.strong_count() > 0);
        }
        // Another core may have made it meanwhile: theirs is the one shown.
        let kept = palettes.entry(key).or_insert_with(|| Kept {
            palette,
            pose: Arc::downgrade(pose),
            _mesh: asset.clone(),
        });
        Some(kept.palette.clone())
    }
}

/// Show `pose` on `instance` until it is shown one of its own.
pub fn show_shared_pose(world: &mut World, instance: Entity, pose: &Arc<SharedPose>) {
    show_shared_poses(world, &[(instance, pose.clone())]);
}

/// Show each pose on its instance until the instance is shown one of its own:
/// what a frame's crowd shows. What is not a skinned mesh is passed over.
///
/// All of it runs on every core but for what is new: an instance's first
/// shared pose, and bounds that have to grow. A pose that takes another's
/// place is written without telling the world's observers: it is the frame's,
/// and who draws or picks the mesh reads it anew each time.
pub fn show_shared_poses(world: &mut World, shown: &[(Entity, Arc<SharedPose>)]) {
    let palettes = world.extension::<Palettes>();
    // By entity index, which of `shown` it is: they are few beside what a
    // hash of each would cost.
    let last = shown.iter().map(|(instance, _)| instance.index()).max();
    let mut turns = vec![NOBODY; last.map_or(0, |last| last as usize + 1)];
    for (turn, (instance, _)) in (0u32..).zip(shown) {
        turns[instance.index() as usize] = turn;
    }
    let mut held: Vec<Held<'_>> = world
        .query_mut::<(&SkeletalMeshComponent, &mut ShownShared)>()
        .filter_map(|(instance, (mesh, shows))| {
            let turn = turns.get_mut(instance.index() as usize)?;
            let (whose, pose) = shown.get(*turn as usize)?;
            (*whose == instance).then(|| {
                *turn = NOBODY;
                (instance, mesh, shows, pose)
            })
        })
        .collect();
    let grown: Vec<(Entity, [f32; 4])> = held
        .par_chunks_mut(CHUNK)
        .flat_map_iter(|held| palettes.show(held))
        .collect();
    for (instance, bounds) in grown {
        if let Some(mut mesh) = world.get_mut::<SkeletalMeshComponent>(instance) {
            mesh.bounds_local = bounds;
        }
    }
    for turn in turns.into_iter().filter(|turn| *turn != NOBODY) {
        let (instance, pose) = &shown[turn as usize];
        let Some(mesh) = world.get::<SkeletalMeshComponent>(*instance) else {
            continue;
        };
        let bounds = shared_palette(world, mesh, pose)
            .and_then(|palette| palette.bounds)
            .and_then(|bounds| around(mesh.bounds_local, bounds));
        if let (Some(bounds), Some(mut mesh)) =
            (bounds, world.get_mut::<SkeletalMeshComponent>(*instance))
        {
            mesh.bounds_local = bounds;
        }
        world.insert(*instance, ShownShared(pose.clone()));
    }
}

/// No turn in what is shown.
const NOBODY: u32 = u32::MAX;

/// Instances a core shows poses on at a time, looking the palettes up under
/// one hold of their lock.
const CHUNK: usize = 128;

/// An instance that shows shared poses already, and the one it is to show.
type Held<'a> = (
    Entity,
    &'a SkeletalMeshComponent,
    &'a mut ShownShared,
    &'a Arc<SharedPose>,
);

impl Palettes {
    /// Show each its pose. The bounds of those that have to grow: they hold
    /// every pose an instance has shown with others, so they grow a few times
    /// and then stay, where a sphere for each pose would be a write to the
    /// mesh every time.
    fn show(&self, held: &mut [Held<'_>]) -> Vec<(Entity, [f32; 4])> {
        let mut unmade = Vec::new();
        let mut grown = Vec::new();
        {
            let palettes = self.0.read().unwrap_or_else(PoisonError::into_inner);
            for (at, (instance, mesh, shows, pose)) in held.iter_mut().enumerate() {
                if !Arc::ptr_eq(&shows.0, pose) {
                    shows.0 = (*pose).clone();
                }
                let Some(asset) = &mesh.loaded_mesh else {
                    continue;
                };
                match palettes.get(&palette_key(asset, mesh, pose)) {
                    Some(kept) => grown.extend(
                        (kept.palette.bounds)
                            .and_then(|bounds| around(mesh.bounds_local, bounds))
                            .map(|bounds| (*instance, bounds)),
                    ),
                    None => unmade.push(at),
                }
            }
        }
        for at in unmade {
            let (instance, mesh, _, pose) = &held[at];
            grown.extend(
                (self.of(mesh, pose))
                    .and_then(|palette| palette.bounds)
                    .and_then(|bounds| around(mesh.bounds_local, bounds))
                    .map(|bounds| (*instance, bounds)),
            );
        }
        grown
    }
}

/// Show a pose of the mesh's own.
pub fn show_own_pose(
    world: &mut World,
    instance: Entity,
    bones: Arc<[String]>,
    pose: Vec<[[f32; 4]; 4]>,
    curves: PoseCurves,
) {
    show_own_poses(
        world,
        vec![OwnPose {
            instance,
            bones,
            pose,
            curves,
        }],
    );
}

/// Show each instance a pose of its own: what a frame's cast shows, posed on
/// every core and written on one. What is not a skinned mesh is passed over.
pub fn show_own_poses(world: &mut World, shown: Vec<OwnPose>) {
    let reader: &World = world;
    let posed: Vec<_> = shown
        .par_iter()
        .with_min_len(8)
        .map(|own| {
            let mesh = reader.get::<SkeletalMeshComponent>(own.instance)?;
            Some(mesh.posed(&own.bones, &own.pose, &own.curves))
        })
        .collect();
    for (own, posed) in shown.into_iter().zip(posed) {
        let Some(posed) = posed else { continue };
        let shared = world.get::<ShownShared>(own.instance).is_some();
        if shared {
            world.remove::<ShownShared>(own.instance);
        }
        let Some(mut mesh) = world.get_mut::<SkeletalMeshComponent>(own.instance) else {
            continue;
        };
        mesh.place(own.bones, own.pose, own.curves, posed);
        if shared {
            mesh.begin_anew();
        }
    }
}

/// Nobody shows `instance` shared poses any more: the last one is its own.
pub(super) fn keep_shared_pose(world: &mut World, instance: Entity) {
    if let Some(ShownShared(pose)) = world.get::<ShownShared>(instance).cloned() {
        let (bones, curves) = (pose.bones.clone(), pose.curves.clone());
        show_own_pose(world, instance, bones, pose.pose.clone(), curves);
    }
}

impl SkeletalMeshComponent {
    /// The pose it shows now is its first: it did not move here from the one
    /// before, and its bounds are this pose's alone.
    fn begin_anew(&mut self) {
        self.previous_palette.clear();
        if let Some(bounds) = self
            .skin_bounds
            .posed(&self.bone_palette, &self.morphs.weights)
        {
            self.bounds_local = bounds;
        }
    }
}

/// The sphere around both, with room to spare, or `None` where `held` holds
/// `new` already.
pub(super) fn around(held: [f32; 4], new: [f32; 4]) -> Option<[f32; 4]> {
    const ROOM: f32 = 1.05;
    let center = |s: [f32; 4]| glam::Vec3::new(s[0], s[1], s[2]);
    let (a, b) = (center(held), center(new));
    let apart = a.distance(b);
    if apart + new[3] <= held[3] {
        return None;
    }
    if apart + held[3] <= new[3] {
        return Some([b.x, b.y, b.z, new[3] * ROOM]);
    }
    let radius = (apart + held[3] + new[3]) * 0.5;
    let at = a.lerp(b, (radius - held[3]) / apart.max(f32::MIN_POSITIVE));
    Some([at.x, at.y, at.z, radius * ROOM])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_grow_until_they_hold_every_pose() {
        assert_eq!(around([0.0, 0.0, 0.0, 2.0], [1.0, 0.0, 0.0, 1.0]), None);
        for (held, new) in [
            ([0.0, 0.0, 0.0, 1.0], [3.0, 0.0, 0.0, 1.0]),
            ([0.0, 0.0, 0.0, 1.0], [0.1, 0.0, 0.0, 5.0]),
            ([2.0, 1.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.5]),
        ] {
            let grown = around(held, new).expect("it does not hold it");
            assert_eq!(around(grown, held), None);
            assert_eq!(around(grown, new), None);
        }
    }
}
