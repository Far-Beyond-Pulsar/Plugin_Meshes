//! A streamed level's meshes while their cells are out: each drawn from the
//! atlas its object is drawn from at that distance.
//!
//! ```text
//! level worker   Maker          the meshes with an impostor that may be out
//! package        Written        the same, for a level that was split there
//! world          MeshStandIns   on an entity of its own, beside the
//!                               ImpostorWants that hold their atlases
//! host frame     StandInHost    a row a mesh, rewritten when the frame's origin
//!                               moves; a word a mesh, when its cell comes or goes
//! graph          helio_pass_impostor::StandIns
//! ```

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use engine_backend::scene::SceneWorldExt as _;
use engine_backend::scene::level_streaming::stand_ins::{
    ObjectsOut, OutCursor, PlaceStandIns, StandInMaker, StandInObject, StandIns as ClassStandIns,
};
use glam::{DVec3, Mat3, Mat4, Vec3};
use helio_mesh_api::{
    GpuDrawCall, GpuInstanceData, INSTANCE_FLAG_IMPOSTOR, INSTANCE_FLAG_IMPOSTOR_ALONE,
    INSTANCE_FLAG_IMPOSTOR_READY, INSTANCE_FLAG_NO_DECALS, INSTANCE_FLAG_RECEIVES_SHADOW,
    ImpostorWant, ImpostorWants, REPRESENTATION_IMPOSTOR_FIRST, REPRESENTATION_SLOT_SHIFT,
};
use helio_pass_impostor::{ImpostorRuntime, StandInBuffers, StandIns, stand_in_groups};
use pulsar_scene_model::attachments::enabled_components_of;
use pulsar_scenedb::{Entity, World};

use crate::StaticMeshComponent;
use crate::streaming::static_mesh_sphere;

/// The meshes' `ClassSpec::stand_ins`.
pub const STATIC_MESH_STAND_INS: ClassStandIns = ClassStandIns {
    maker: || Box::<Maker>::default(),
    read: |written| {
        let written: Written = serde::Deserialize::deserialize(written).ok()?;
        let made = written.read()?;
        Some(Box::new(made))
    },
};

/// One mesh of the level.
#[derive(Clone, Debug)]
struct Placed {
    /// The object it is on, as [`ObjectsOut`] and as the level name it.
    number: u32,
    id: Box<str>,
    position: DVec3,
    basis: Mat3,
    /// Which of the wants its atlas is.
    want: usize,
    decals: bool,
}

#[derive(Default)]
struct Maker {
    /// `number` is the object's index until [`StandInMaker::finish`].
    placed: Vec<Placed>,
    /// A mesh asset and its material slots (JSON), and their want.
    sources: HashMap<(String, String), usize>,
    /// The bounding sphere of each mesh asset, in its own space.
    spheres: HashMap<String, Option<[f32; 4]>>,
}

impl StandInMaker for Maker {
    fn add(&mut self, object: StandInObject<'_>, component: &dyn Any) {
        let Some(mesh) = component.downcast_ref::<StaticMeshComponent>() else {
            return;
        };
        let deforms = helio::Movability::from(mesh.movability).can_deform();
        // Surfaces an old level keeps apart are put on the slots in the world.
        let old = mesh.legacy_material_override.is_some();
        if !mesh.impostor || mesh.cut_away || deforms || old {
            return;
        }
        let basis = glam::DMat3::from_mat4(*object.transform).as_mat3();
        if basis.determinant() == 0.0 {
            return;
        }
        let asset = mesh.mesh_asset.as_str().trim();
        // A level names the same few meshes thousands of times.
        if !self.spheres.contains_key(asset) {
            let sphere = static_mesh_sphere(mesh);
            self.spheres.insert(asset.to_owned(), sphere);
        }
        if self.spheres[asset].is_none() {
            return;
        }
        let materials = match mesh.material_slots.slots.is_empty() {
            true => Ok(String::new()),
            false => serde_json::to_string(&mesh.material_slots),
        };
        let Ok(materials) = materials else {
            return;
        };
        let source = (asset.to_owned(), materials);
        let next = self.sources.len();
        self.placed.push(Placed {
            number: object.index as u32,
            id: object.id.into(),
            position: object.transform.w_axis.truncate(),
            basis,
            want: *self.sources.entry(source).or_insert(next),
            decals: mesh.receives_decals,
        });
    }

    fn finish(
        mut self: Box<Self>,
        number: &dyn Fn(usize) -> Option<u32>,
    ) -> Option<Box<dyn PlaceStandIns>> {
        self.placed.retain_mut(|placed| {
            let number = number(placed.number as usize);
            placed.number = number.unwrap_or_default();
            number.is_some()
        });
        if self.placed.is_empty() {
            return None;
        }
        self.placed.sort_by_key(|placed| placed.number);
        // Only the atlases of what is left are held.
        let mut sources: Vec<_> = self.sources.into_iter().collect();
        sources.sort_by_key(|(_, index)| *index);
        let mut renumbered = vec![None; sources.len()];
        let mut wants = Vec::new();
        let mut spheres = Vec::new();
        for placed in &mut self.placed {
            placed.want = *renumbered[placed.want].get_or_insert_with(|| {
                let (mesh, materials) = &sources[placed.want].0;
                wants.push(ImpostorWant::new(mesh.clone(), materials.clone()));
                let sphere = self.spheres.get(mesh).copied().flatten();
                spheres.push(sphere.unwrap_or_default());
                wants.len() - 1
            });
        }
        Some(Box::new(Made {
            placed: self.placed,
            wants,
            spheres,
        }))
    }
}

struct Made {
    /// In the order of their numbers.
    placed: Vec<Placed>,
    wants: Vec<ImpostorWant>,
    /// The bounding sphere of each want's mesh, in its own space.
    spheres: Vec<[f32; 4]>,
}

/// [`Made`] in a level's package.
#[derive(serde::Serialize, serde::Deserialize)]
struct Written {
    /// Mesh asset, material slots and bounding sphere of each want.
    wants: Vec<(String, String, [f32; 4])>,
    /// Number, id, position, basis, want and whether it takes decals.
    placed: Vec<(u32, Box<str>, DVec3, Mat3, usize, bool)>,
}

impl Written {
    fn of(made: &Made) -> Self {
        let want = |(want, sphere): (&ImpostorWant, &[f32; 4])| {
            let mesh = want.mesh_asset().to_owned();
            (mesh, want.materials().to_owned(), *sphere)
        };
        let placed = |it: &Placed| {
            let id = it.id.clone();
            (it.number, id, it.position, it.basis, it.want, it.decals)
        };
        Self {
            wants: made.wants.iter().zip(&made.spheres).map(want).collect(),
            placed: made.placed.iter().map(placed).collect(),
        }
    }

    /// `None` when it names a want it does not have.
    fn read(self) -> Option<Made> {
        let known = self.wants.len();
        let placed = |(number, id, position, basis, want, decals)| {
            let placed = Placed {
                number,
                id,
                position,
                basis,
                want,
                decals,
            };
            (want < known).then_some(placed)
        };
        let placed = self.placed.into_iter().map(placed);
        let placed = placed.collect::<Option<Vec<_>>>()?;
        let want = |(mesh, materials, sphere): (String, String, _)| {
            (ImpostorWant::new(mesh, materials), sphere)
        };
        let (wants, spheres) = self.wants.into_iter().map(want).unzip();
        Some(Made {
            placed,
            wants,
            spheres,
        })
    }
}

impl PlaceStandIns for Made {
    fn place(self: Box<Self>, world: &mut World, holder: Entity, out: ObjectsOut) {
        world.insert(holder, ImpostorWants(self.wants.clone()));
        world.insert(
            holder,
            MeshStandIns {
                placed: self.placed.into(),
                wants: self.wants.into(),
                spheres: self.spheres.into(),
                out,
            },
        );
    }

    fn write(&self) -> serde_json::Value {
        serde_json::to_value(Written::of(self)).unwrap_or_default()
    }
}

/// The meshes of the level in the world that may be out of it.
pub struct MeshStandIns {
    placed: Arc<[Placed]>,
    wants: Arc<[ImpostorWant]>,
    spheres: Arc<[[f32; 4]]>,
    out: ObjectsOut,
}

/// The rows of `placed` around the frame's `origin`, with the sphere of each
/// want's mesh.
fn rows(placed: &[Placed], spheres: &[[f32; 4]], origin: DVec3) -> Vec<GpuInstanceData> {
    let row = |(index, mesh): (usize, &Placed)| {
        let basis = mesh.basis;
        let position = (mesh.position - origin).as_vec3();
        let mut model = Mat4::from_mat3(basis);
        model.w_axis = position.extend(1.0);
        let model = model.to_cols_array();
        let normal = basis.inverse().transpose();
        let mut normal_mat = [0.0; 12];
        for (column, out) in [normal.x_axis, normal.y_axis, normal.z_axis]
            .iter()
            .zip(normal_mat.chunks_exact_mut(4))
        {
            out[..3].copy_from_slice(&column.to_array());
        }
        let [x, y, z, radius] = spheres[mesh.want];
        let largest = [basis.x_axis, basis.y_axis, basis.z_axis]
            .map(Vec3::length)
            .into_iter()
            .fold(0.0, f32::max);
        let center = basis * Vec3::new(x, y, z) + position;
        GpuInstanceData {
            model,
            normal_mat,
            bounds: center.extend(radius * largest).to_array(),
            prev_model: model,
            mesh_id: 0,
            material_id: 0,
            flags: INSTANCE_FLAG_IMPOSTOR
                | INSTANCE_FLAG_IMPOSTOR_READY
                | INSTANCE_FLAG_IMPOSTOR_ALONE
                | INSTANCE_FLAG_RECEIVES_SHADOW
                | if mesh.decals {
                    0
                } else {
                    INSTANCE_FLAG_NO_DECALS
                },
            object_row: index as u32,
        }
    };
    placed.iter().enumerate().map(row).collect()
}

/// Whether the object `id` draws itself, or is not to be drawn.
fn draws_itself(world: &World, id: &str) -> bool {
    world.entity_for(id).is_none_or(|object| {
        enabled_components_of::<StaticMeshComponent>(world, object)
            .iter()
            .all(|(_, mesh)| !mesh.source_vertices().is_empty())
    })
}

/// Which of a level's stand-ins are drawn, and from which slots.
struct Shown {
    placed: Arc<[Placed]>,
    wants: Arc<[ImpostorWant]>,
    spheres: Arc<[[f32; 4]]>,
    out: ObjectsOut,
    cursor: OutCursor,
    drawn: Vec<bool>,
    /// Those whose object is in the world and does not draw itself yet.
    arriving: Vec<usize>,
    /// The atlas slot of each want, once it is resident.
    slots: Vec<Option<u32>>,
    /// The revisions `slots` is of: the runtime's and the wants'.
    slots_of: Option<(u64, u64)>,
    words: Vec<u32>,
}

impl Shown {
    fn new(of: &MeshStandIns, most: usize) -> Self {
        let mut placed = of.placed.clone();
        if placed.len() > most {
            tracing::warn!(
                "{} far meshes of the level are not drawn: this device holds {most}",
                placed.len() - most
            );
            placed = placed[..most].into();
        }
        Self {
            drawn: vec![false; placed.len()],
            words: vec![0; placed.len()],
            slots: vec![None; of.wants.len()],
            placed,
            wants: of.wants.clone(),
            spheres: of.spheres.clone(),
            out: of.out.clone(),
            cursor: OutCursor::default(),
            arriving: Vec::new(),
            slots_of: None,
        }
    }

    /// Takes what came and went; the words that changed.
    fn update(
        &mut self,
        world: &World,
        runtime: &ImpostorRuntime,
    ) -> Option<std::ops::Range<usize>> {
        let mut touched = Vec::new();
        let (placed, drawn, arriving) = (&self.placed, &mut self.drawn, &mut self.arriving);
        self.out.read(&mut self.cursor, |number, out| {
            let first = placed.partition_point(|mesh| mesh.number < number);
            let of_it = placed[first..]
                .iter()
                .take_while(|mesh| mesh.number == number);
            for index in first..first + of_it.count() {
                if out {
                    drawn[index] = true;
                    touched.push(index);
                } else if drawn[index] {
                    arriving.push(index);
                }
            }
        });
        // One that went again before it was drawn is no longer arriving.
        if !arriving.is_empty() && !touched.is_empty() {
            let went: HashSet<usize> = touched.iter().copied().collect();
            arriving.retain(|index| !went.contains(index));
        }
        arriving.retain(|&index| {
            let arrived = draws_itself(world, &placed[index].id);
            if arrived {
                drawn[index] = false;
                touched.push(index);
            }
            !arrived
        });

        let wants = self.wants.iter().map(ImpostorWant::revision).sum();
        let revisions = (runtime.revision(), wants);
        if self.slots_of != Some(revisions) {
            self.slots_of = Some(revisions);
            let ready: HashMap<u128, u32> = runtime.ready().into_iter().collect();
            let slots: Vec<_> = self
                .wants
                .iter()
                .map(|want| ready.get(&want.key()?).copied())
                .collect();
            if slots != self.slots {
                self.slots = slots;
                touched = (0..self.placed.len()).collect();
            }
        }

        let mut changed: Option<std::ops::Range<usize>> = None;
        for index in touched {
            let slot = self.slots[self.placed[index].want].filter(|_| self.drawn[index]);
            let word = slot.map_or(0, |slot| {
                REPRESENTATION_IMPOSTOR_FIRST | slot << REPRESENTATION_SLOT_SHIFT
            });
            if std::mem::replace(&mut self.words[index], word) != word {
                let range = changed.get_or_insert(index..index + 1);
                *range = range.start.min(index)..range.end.max(index + 1);
            }
        }
        changed
    }
}

/// One renderer's stand-ins.
#[derive(Default)]
pub(crate) struct StandInHost {
    link: StandIns,
    held: Option<Held>,
}

struct Held {
    holder: Entity,
    shown: Shown,
    buffers: StandInBuffers,
    /// What the rows are relative to.
    origin: Option<DVec3>,
}

impl Held {
    fn new(holder: Entity, of: &MeshStandIns, device: &wgpu::Device) -> Self {
        let limits = device.limits();
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            / size_of::<GpuInstanceData>() as u64;
        let shown = Shown::new(of, usize::try_from(most).unwrap_or(usize::MAX));
        let rows = shown.placed.len();
        let buffer = |label, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let groups = stand_in_groups(rows as u32).len();
        Self {
            holder,
            shown,
            buffers: StandInBuffers {
                instances: buffer("Impostor Stand-Ins", rows * size_of::<GpuInstanceData>()),
                groups: buffer(
                    "Impostor Stand-In Groups",
                    groups * size_of::<GpuDrawCall>(),
                ),
                representation: buffer("Impostor Stand-In Words", rows * size_of::<u32>()),
            },
            origin: None,
        }
    }
}

impl StandInHost {
    /// What a renderer's configuration carries to the passes.
    pub(crate) fn link(&self) -> StandIns {
        self.link.clone()
    }

    /// Brings the rows up to date for a frame around `origin`. One level
    /// streams at a time.
    pub(crate) fn sync(
        &mut self,
        world: &World,
        runtime: &ImpostorRuntime,
        origin: DVec3,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let Some((holder, of)) = world.query::<&MeshStandIns>().next() else {
            if self.held.take().is_some() {
                self.link.publish(None);
            }
            return;
        };
        if self.held.as_ref().is_none_or(|held| held.holder != holder) {
            let held = Held::new(holder, of, device);
            let groups = stand_in_groups(held.shown.placed.len() as u32);
            queue.write_buffer(&held.buffers.groups, 0, bytemuck::cast_slice(&groups));
            self.link.publish(Some(held.buffers.clone()));
            self.held = Some(held);
        }
        let Some(held) = &mut self.held else {
            return;
        };
        if held.origin != Some(origin) {
            profiling::profile_scope!("stand_ins.rows");
            held.origin = Some(origin);
            let rows = rows(&held.shown.placed, &held.shown.spheres, origin);
            queue.write_buffer(&held.buffers.instances, 0, bytemuck::cast_slice(&rows));
        }
        if let Some(changed) = held.shown.update(world, runtime) {
            let words = bytemuck::cast_slice(&held.shown.words[changed.clone()]);
            let at = (changed.start * size_of::<u32>()) as u64;
            queue.write_buffer(&held.buffers.representation, at, words);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placed(number: u32, position: DVec3, basis: Mat3) -> Placed {
        Placed {
            number,
            id: number.to_string().into(),
            position,
            basis,
            want: 0,
            decals: true,
        }
    }

    #[test]
    fn a_row_is_exact_far_from_the_worlds_origin() {
        let origin = DVec3::new(6_400_000.0, 0.0, -2_048.0);
        let scale = Mat3::from_diagonal(Vec3::new(1.0, 3.0, 2.0));
        let turned = Mat3::from_rotation_y(0.5) * scale;
        let mesh = placed(0, origin + DVec3::new(0.125, 2.0, 3.0), turned);
        let row = rows(&[mesh], &[[1.0, 0.0, 0.0, 2.0]], origin)[0];
        assert_eq!(row.model[12..], [0.125, 2.0, 3.0, 1.0]);
        assert_eq!(row.prev_model, row.model, "it stands still");
        assert_eq!(row.bounds[3], 6.0, "by the largest scale");
        let center = turned * Vec3::X + Vec3::new(0.125, 2.0, 3.0);
        assert_eq!(row.bounds[..3], center.to_array());
        // A normal stays at right angles to its surface.
        let normal = Vec3::from_slice(&row.normal_mat[4..]);
        assert!(normal.dot(turned * Vec3::X).abs() < 1e-6);
        assert!(normal.dot(turned * Vec3::Z).abs() < 1e-6);
    }

    #[test]
    fn only_the_atlases_of_what_streams_are_wanted() {
        let mut maker = Maker::default();
        for (index, name) in ["stays", "tree", "rock"].into_iter().enumerate() {
            let source = (format!("{name}.mesh"), String::new());
            maker.sources.insert(source, index);
        }
        for (number, want) in [(3, 0), (2, 2), (1, 1), (0, 2)] {
            let mut mesh = placed(number, DVec3::ZERO, Mat3::IDENTITY);
            mesh.want = want;
            maker.placed.push(mesh);
        }
        // The one at index 3 stays; the others are numbered backwards.
        let number = |index| (index != 3).then(|| 3 - index as u32);
        let made = Box::new(maker).finish(&number).unwrap();
        // As a package has it.
        let made = (STATIC_MESH_STAND_INS.read)(&made.write()).unwrap();
        let mut world = World::new();
        let holder = world.spawn();
        made.place(&mut world, holder, ObjectsOut::default());
        let held = world.get::<MeshStandIns>(holder).unwrap();
        let mesh = |placed: &Placed| held.wants[placed.want].mesh_asset().to_owned();
        let meshes: Vec<_> = held.placed.iter().map(mesh).collect();
        assert_eq!(meshes, ["rock.mesh", "tree.mesh", "rock.mesh"]);
        assert_eq!(world.get::<ImpostorWants>(holder).unwrap().0.len(), 2);
    }
}
