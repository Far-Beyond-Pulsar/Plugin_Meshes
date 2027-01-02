//! The placements of a mesh instance set as sub-objects: the viewport picks one
//! placement, not only the object that holds a million.
//!
//! Nothing is kept an instance: a ray goes over the set's cells
//! ([`crate::instanced_mesh_host::Placements`]), nearest first, reads the
//! records of those it crosses from the file and tests the mesh's box, then its
//! triangles, under each. The handle is the component's place on the object and
//! the record's index in its set.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use engine_backend::scene::pick::{
    InstanceInfo, PickHit, PickRay, PickShape, RayTest, SelectionVolume, SubObjectFns, VolumeHits,
    VolumeRelation,
};
use glam::{EulerRot, Mat3, Vec3};
use helio_mesh_api::{MeshInstanceCell, MeshInstanceRecord, OwnedGeometryWants};
use pulsar_scene_model::attachments::enabled_components_of;
use pulsar_scene_model::shown::is_shown;
use pulsar_scene_model::{HandleSet, InstanceHandle};
use pulsar_scenedb::{Entity, World};
use std::sync::Arc;

use crate::components::{InstancedMeshComponent, StaticMeshComponent};
use crate::instanced_mesh_host::{InstancedMeshPlacements, Placements};

/// What the plugin's root registers (`PickRegistration::sub_objects`).
pub static SUB_OBJECTS: SubObjectFns = SubObjectFns {
    noun: "instances",
    pick_ray,
    resolve,
    count,
    // Handles are record numbers, but no step holds any: the set is not edited here.
    numbering: None,
    pick_volume: Some(pick_volume),
    // A placement is a record of a file a tool wrote: it is edited there.
    apply: None,
};

const SET_SHIFT: u32 = 32;

fn handle_of(set: usize, index: u32) -> InstanceHandle {
    InstanceHandle(((set as u64) << SET_SHIFT) | u64::from(index))
}

/// One component's set, with the box of its mesh.
struct Set<'a> {
    /// The component's place on the object.
    at: usize,
    component: &'a InstancedMeshComponent,
    placements: Arc<Placements>,
    reach: Vec<[f32; 3]>,
    min: Vec3,
    max: Vec3,
}

/// The object's sets whose mesh and placements are known.
fn sets(world: &World, object: Entity) -> Vec<Set<'_>> {
    enabled_components_of::<InstancedMeshComponent>(world, object)
        .into_iter()
        .enumerate()
        .filter_map(|(at, (entity, component))| {
            let placements = Arc::clone(&world.get::<InstancedMeshPlacements>(entity)?.0);
            let info = world.get::<OwnedGeometryWants>(entity)?.0.first()?.info()?;
            let reach = placements
                .reach
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            Some(Set {
                at,
                component,
                placements,
                reach,
                min: info.mesh.min.into(),
                max: info.mesh.max.into(),
            })
        })
        .collect()
}

/// The matrix of a record.
fn axes(record: &MeshInstanceRecord) -> Mat3 {
    Mat3::from_cols_array_2d(&record.columns())
}

/// The box around a mesh box under a record.
fn placed_box(record: &MeshInstanceRecord, min: Vec3, max: Vec3) -> (Vec3, Vec3) {
    let m = axes(record);
    let middle = m * ((min + max) * 0.5) + Vec3::from(record.position);
    let half = (max - min) * 0.5;
    let half = m.x_axis.abs() * half.x + m.y_axis.abs() * half.y + m.z_axis.abs() * half.z;
    (middle - half, middle + half)
}

/// Where a ray enters a box, the origin inside it at 0.
fn enter(min: Vec3, max: Vec3, origin: Vec3, direction: Vec3) -> Option<f32> {
    let (mut near, mut far) = (0f32, f32::INFINITY);
    for k in 0..3 {
        if direction[k] == 0.0 {
            if origin[k] < min[k] || origin[k] > max[k] {
                return None;
            }
            continue;
        }
        let (a, b) = (
            (min[k] - origin[k]) / direction[k],
            (max[k] - origin[k]) / direction[k],
        );
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    (near <= far).then_some(near)
}

impl Set<'_> {
    /// The loaded cells, each with the box around its placed meshes.
    fn cells(&self) -> impl Iterator<Item = (&MeshInstanceCell, Vec3, Vec3)> {
        let radius = self.min.abs().max(self.max.abs()).length();
        self.placements
            .cells()
            .iter()
            .zip(&self.reach)
            .map(move |(cell, reach)| {
                let reach = Vec3::from(*reach) * radius;
                (
                    cell,
                    Vec3::from(cell.min) - reach,
                    Vec3::from(cell.max) + reach,
                )
            })
    }

    fn open(&self) -> Option<impl std::io::Read + std::io::Seek> {
        engine_fs::virtual_fs::open_read(&self.placements.path).ok()
    }

    fn records(
        &self,
        file: &mut (impl std::io::Read + std::io::Seek),
        first: u32,
        count: u32,
    ) -> Vec<MeshInstanceRecord> {
        self.placements
            .index
            .records(file, self.placements.set, first, count)
            .unwrap_or_default()
    }

    /// The placements a ray hits, by index and distance.
    fn hits(&self, world: &World, origin: Vec3, direction: Vec3) -> Vec<(u32, f32)> {
        let mut crossed: Vec<(f32, &MeshInstanceCell)> = self
            .cells()
            .filter_map(|(cell, min, max)| Some((enter(min, max, origin, direction)?, cell)))
            .collect();
        if crossed.is_empty() {
            return Vec::new();
        }
        crossed.sort_by(|a, b| a.0.total_cmp(&b.0));
        let Some(mut file) = self.open() else {
            return Vec::new();
        };
        let mesh = *self
            .placements
            .mesh
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let mesh = mesh.and_then(|entity| world.get::<StaticMeshComponent>(entity));
        let mut nearest = f32::INFINITY;
        let mut out = Vec::new();
        for (entered, cell) in crossed {
            if entered > nearest {
                break;
            }
            for (k, record) in self
                .records(&mut file, cell.first, cell.count)
                .iter()
                .enumerate()
            {
                let m = axes(record);
                // Flattened to nothing: there is no surface to hit.
                if m.determinant() == 0.0 {
                    continue;
                }
                let into = m.inverse();
                // The direction is taken along, so the distance stands.
                let (o, d) = (
                    into * (origin - Vec3::from(record.position)),
                    into * direction,
                );
                let Some(boxed) = enter(self.min, self.max, o, d) else {
                    continue;
                };
                let hit = match mesh.filter(|mesh| mesh.source_vertices().len() >= 3) {
                    Some(mesh) => crate::mesh_spatial::raycast_mesh(
                        mesh.source_key(),
                        mesh.source_vertices(),
                        mesh.source_indices(),
                        o,
                        d,
                    ),
                    None => Some(boxed),
                };
                if let Some(t) = hit.filter(|t| *t >= 0.0 && t.is_finite()) {
                    nearest = nearest.min(t);
                    out.push((cell.first + k as u32, t));
                }
            }
        }
        out
    }
}

/// The box around the object's sets.
pub fn pick_shape(world: &World, object: Entity) -> Option<PickShape> {
    let boxed = sets(world, object)
        .iter()
        .flat_map(|set| {
            set.cells()
                .map(|(_, min, max)| (min, max))
                .collect::<Vec<_>>()
        })
        .reduce(|(min, max), (a, b)| (min.min(a), max.max(b)))?;
    Some(PickShape::Custom {
        min: boxed.0,
        max: boxed.1,
    })
}

/// The nearest placement a local ray hits (`PickRegistration::hit`).
pub fn hit(world: &World, object: Entity, ray: &PickRay) -> Option<RayTest> {
    let sets = sets(world, object);
    if sets.is_empty() {
        return None;
    }
    let hits = sets
        .iter()
        .flat_map(|set| set.hits(world, ray.origin, ray.direction));
    Some(RayTest::Done(hits.map(|(_, t)| t).min_by(f32::total_cmp)))
}

fn pick_ray(
    world: &World,
    object: Entity,
    origin: Vec3,
    direction: Vec3,
    limit: usize,
    out: &mut Vec<PickHit>,
) {
    if !is_shown(world, object) {
        return;
    }
    for set in sets(world, object) {
        let hits = set.hits(world, origin, direction);
        out.extend(hits.into_iter().map(|(index, distance)| PickHit {
            handle: handle_of(set.at, index),
            distance,
        }));
    }
    out.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    out.truncate(limit);
}

/// The placements whose box's middle is inside the volume, at most `limit`.
fn pick_volume(
    world: &World,
    object: Entity,
    volume: &SelectionVolume,
    limit: usize,
) -> VolumeHits {
    let mut ranges = Vec::new();
    let mut left = limit as u64;
    let mut truncated = false;
    if !is_shown(world, object) {
        return VolumeHits::default();
    }
    'sets: for set in sets(world, object) {
        let mut file = None;
        for (cell, min, max) in set.cells() {
            // The middles are in the box around the placed meshes.
            let inside = match volume.relation(min, max) {
                VolumeRelation::Outside => continue,
                VolumeRelation::Inside => {
                    vec![(handle_of(set.at, cell.first).0, u64::from(cell.count))]
                }
                VolumeRelation::Partial => {
                    if file.is_none() {
                        file = set.open();
                    }
                    let Some(file) = &mut file else {
                        continue 'sets;
                    };
                    let records = set.records(file, cell.first, cell.count);
                    let middle = (set.min + set.max) * 0.5;
                    records
                        .iter()
                        .enumerate()
                        .filter(|(_, record)| {
                            volume.contains(axes(record) * middle + Vec3::from(record.position))
                        })
                        .map(|(k, _)| (handle_of(set.at, cell.first + k as u32).0, 1))
                        .collect()
                }
            };
            for (start, count) in inside {
                if count > left {
                    truncated = true;
                }
                let taken = count.min(left);
                ranges.push((start, taken));
                left -= taken;
                if truncated {
                    break 'sets;
                }
            }
        }
    }
    VolumeHits {
        set: HandleSet::from_ranges(ranges),
        truncated,
    }
}

fn resolve(world: &World, object: Entity, handle: InstanceHandle) -> Option<InstanceInfo> {
    let (at, index) = ((handle.0 >> SET_SHIFT) as usize, handle.0 as u32);
    let set = sets(world, object).into_iter().find(|set| set.at == at)?;
    let record = *set.records(&mut set.open()?, index, 1).first()?;
    let m = axes(&record);
    // A sheared matrix has no such parts: the nearest are shown.
    let (scale, rotation, _) = glam::Mat4::from_mat3(m).to_scale_rotation_translation();
    let (yaw, pitch, roll) = rotation.to_euler(EulerRot::YXZ);
    let mesh = set.component.mesh_asset.as_str();
    let name = mesh.rsplit(['/', '\\']).next().unwrap_or(mesh);
    Some(InstanceInfo {
        position: record.position.map(f64::from),
        rotation: [pitch.to_degrees(), yaw.to_degrees(), roll.to_degrees()],
        scale: scale.to_array(),
        bounds: placed_box(&record, set.min, set.max),
        label: format!("{name} #{index}"),
    })
}

/// How many placements the object's sets have.
fn count(world: &World, object: Entity) -> u64 {
    enabled_components_of::<InstancedMeshComponent>(world, object)
        .into_iter()
        .filter_map(|(entity, _)| world.get::<InstancedMeshPlacements>(entity))
        .map(|placements| u64::from(placements.0.count()))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_mesh_api::{
        MeshInstanceIndex, OwnedGeometryInfo, OwnedGeometryWant, OwnedMesh, write_mesh_instances,
    };
    use pulsar_scene_model::attachments::{NewInstance, spawn_instance};

    /// An object with one set in a file: `records` of a mesh that fills `min` to `max`.
    fn object_with(
        name: &str,
        records: Vec<MeshInstanceRecord>,
        min: [f32; 3],
        max: [f32; 3],
    ) -> (World, Entity, Vec<MeshInstanceRecord>) {
        let path = std::env::temp_dir().join(format!(
            "pulsar_pick_{name}_{}.meshinstances",
            std::process::id()
        ));
        let mut sets = [("rock.mesh".to_owned(), records)];
        let mut bytes = Vec::new();
        write_mesh_instances(&mut bytes, &mut sets).unwrap();
        std::fs::write(&path, &bytes).unwrap();
        let index = MeshInstanceIndex::read(&mut std::io::Cursor::new(&bytes)).unwrap();
        let sorted = std::mem::take(&mut sets[0].1);
        let reach = index.sets[0]
            .cells
            .iter()
            .map(|cell| {
                let own = &sorted[cell.first as usize..(cell.first + cell.count) as usize];
                helio_mesh_api::instance_set_rows::MeshSetCell::new(cell, own, 0, 0).reach
            })
            .collect();
        let mut world = World::new();
        let object = world.spawn();
        let entity = spawn_instance(
            &mut world,
            object,
            NewInstance::new("InstancedMeshComponent"),
        )
        .unwrap();
        world.insert(
            entity,
            InstancedMeshComponent {
                mesh_asset: crate::components::MeshAssetPath::new("a/rock.mesh"),
                ..Default::default()
            },
        );
        let want = OwnedGeometryWant::new("a/rock.mesh", "");
        want.publish(Some(Arc::new(OwnedGeometryInfo {
            mesh: OwnedMesh {
                first_index: 0,
                index_count: 0,
                base_vertex: 0,
                min,
                max,
            },
            section_first: 0,
            sections: Arc::new([]),
        })));
        world.insert(entity, OwnedGeometryWants(vec![want]));
        let placements = Placements {
            path,
            index: Arc::new(index),
            set: 0,
            reach: std::sync::RwLock::new(reach),
            clumps: Default::default(),
            mesh: Default::default(),
        };
        world.insert(entity, InstancedMeshPlacements(Arc::new(placements)));
        (world, object, sorted)
    }

    /// A grid of 40 by 40, 10 m apart; one is mirrored and long along its own y.
    fn grid() -> Vec<MeshInstanceRecord> {
        (0..1600)
            .map(|i| {
                let at = [(i % 40) as f32 * 10.0, 0.0, (i / 40) as f32 * 10.0];
                let m = if i == 820 {
                    [[-1.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 1.0]]
                } else {
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                };
                MeshInstanceRecord::new(at, m, 0).unwrap()
            })
            .collect()
    }

    #[test]
    fn a_ray_finds_the_placement_it_meets_first() {
        let (world, object, sorted) = object_with("ray", grid(), [0.0; 3], [1.0; 3]);
        assert_eq!(count(&world, object), 1600);
        // Down onto the mirrored one's box, which is on the other side of its pivot.
        let mut hits = Vec::new();
        pick_ray(
            &world,
            object,
            Vec3::new(199.5, 50.0, 200.5),
            Vec3::NEG_Y,
            8,
            &mut hits,
        );
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert!((hits[0].distance - 44.0).abs() < 1e-3, "it is 6 m high");
        let info = resolve(&world, object, hits[0].handle).unwrap();
        assert_eq!(info.position, [200.0, 0.0, 200.0]);
        assert_eq!(
            sorted[hits[0].handle.0 as usize].position,
            [200.0, 0.0, 200.0]
        );
        assert!(
            (info.scale[0] * info.scale[1] * info.scale[2] + 6.0).abs() < 1e-3,
            "{:?}",
            info.scale
        );
        assert!(info.bounds.0.distance(Vec3::new(199.0, 0.0, 200.0)) < 1e-2);
        // Its neighbours' side of the pivot is empty, and so is the ground between.
        hits.clear();
        pick_ray(
            &world,
            object,
            Vec3::new(200.5, 50.0, 200.5),
            Vec3::NEG_Y,
            8,
            &mut hits,
        );
        assert!(hits.is_empty(), "{hits:?}");
        // Along a row the nearest comes first.
        pick_ray(
            &world,
            object,
            Vec3::new(-5.0, 0.5, 100.5),
            Vec3::X,
            3,
            &mut hits,
        );
        assert_eq!(
            resolve(&world, object, hits[0].handle).unwrap().position,
            [0.0, 0.0, 100.0]
        );
        let origin = Vec3::new(-5.0, 0.5, 100.5);
        let ray = PickRay {
            origin,
            direction: Vec3::X,
            world_origin: origin.as_dvec3(),
            world_direction: glam::DVec3::X,
        };
        let hit = super::hit(&world, object, &ray);
        assert_eq!(hit.map(RayTest::resolve), Some(Some(5.0)));
    }

    #[test]
    fn a_box_takes_what_is_in_it() {
        let (world, object, _) = object_with("box", grid(), [0.0; 3], [1.0; 3]);
        let side = |normal: Vec3, d: f32| normal.extend(d);
        // Everything below x = 95: ten columns of forty.
        let volume = SelectionVolume::new(vec![side(Vec3::NEG_X, 95.0)], Vec3::ZERO);
        let found = pick_volume(&world, object, &volume, 10_000);
        assert_eq!((found.set.len(), found.truncated), (400, false));
        let some = pick_volume(&world, object, &volume, 100);
        assert_eq!((some.set.len(), some.truncated), (100, true));
    }
}
