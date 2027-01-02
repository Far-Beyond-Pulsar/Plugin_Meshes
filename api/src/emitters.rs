//! Emitting meshes as the frame's lights see them: the table the meshes'
//! ray-traced projections publish ([`RAY_EMITTERS`]) and the meshes' light
//! sampler reads (the sampler's records, the bottom-level trees over each
//! shape's triangles, and the evaluation of a point on one).
//!
//! - **Instances** ([`RayEmitter`], one a slot): a traced section whose
//!   material may emit (`helio_mats::FLAG_EMITS`), kept by a **stable
//!   slot** for as long as the section lives: its object-to-frame transform,
//!   its shape's slot, its space. Its slot never follows the TLAS's rows (a
//!   re-layout moves nothing here), and a section the projection's culling
//!   leaves out of the TLAS keeps its slot (its light reaches far even where
//!   its geometry is not traced). A traced row names its slot
//!   ([`crate::RayInstance::emitter`]), so a hit on an emitter finds its
//!   light again.
//! - **Shapes** ([`RayEmitterShape`], one a slot): what an instance emits
//!   from, shared by every instance of it: the mesh's triangles of the
//!   section (pool ranges), its material and program. A shape is keyed by
//!   its geometry, its section, its material and the material's revision, so
//!   a material that changes is a new shape ([`RayEmitterShape::serial`]):
//!   its triangles' power is baked again, never because an instance moved.
//!
//! Skinned and deforming meshes, and virtual geometry's proxies, are not
//! emitters here: their triangles move in the object (a bottom tree in the
//! object's space would be stale); their emission stays emission at hits.
//!
//! Cost: a section's rows are written when it is evaluated or moves (the
//! projection's own cadence), uploaded in ranges; nothing a frame scans
//! every emitter on the CPU.

use std::collections::HashMap;
use std::sync::Arc;

/// [`RayEmitter::info`]: the slot holds an emitter.
pub const RAY_EMITTER_LIVE: u32 = 1;
/// [`RayEmitter::info`]: its material is two-sided (both faces emit).
pub const RAY_EMITTER_TWO_SIDED: u32 = 2;
/// [`RayEmitter::info`] bit: its object may move, so a light query for what
/// never moves (`QUERY_FIXED_LIGHTS`) takes nothing from it.
pub const RAY_EMITTER_MOVABLE: u32 = 4;
/// [`RayEmitter::info`]: where its coordinate space slot is (8 bits).
pub const RAY_EMITTER_SPACE_SHIFT: u32 = 8;

/// One emitting section instance ([`RAY_EMITTERS`]'s `instances`), 64
/// bytes: its object-to-frame transform (a TLAS row's three rows), its
/// shape's slot, its [`RAY_EMITTER_LIVE`], [`RAY_EMITTER_TWO_SIDED`] bits
/// and space slot.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayEmitter {
    pub transform: [[f32; 4]; 3],
    pub shape: u32,
    pub info: u32,
    pub _pad: [u32; 2],
}

/// What a shape emits from ([`RAY_EMITTERS`]'s `shapes`), 32 bytes: its
/// triangles (`triangles` of them from pool index `first_index`, plus
/// `base_vertex`, as a [`crate::RayInstance`] names them), its material's
/// row and program, its `RAY_INSTANCE_*` flags, and a serial that changes
/// whenever the slot holds another shape (its bake is then stale).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayEmitterShape {
    pub first_index: u32,
    pub base_vertex: u32,
    pub flags: u32,
    pub material: u32,
    pub program: u32,
    pub triangles: u32,
    pub serial: u32,
    pub _pad: u32,
}

/// The frame's emitting sections, published by the projection that writes
/// [`crate::RAY_INSTANCES`] ([`RAY_EMITTERS`]).
#[derive(Clone, Debug)]
pub struct RayEmitters {
    /// [`RayEmitter`] rows, `instance_slots` of them.
    pub instances: wgpu::Buffer,
    /// [`RayEmitterShape`] rows, as [`Self::shapes`] holds them.
    pub shapes_buffer: wgpu::Buffer,
    /// The shapes on the CPU (the sampler plans its bakes from them).
    pub shapes: Arc<Vec<RayEmitterShape>>,
    pub instance_slots: u32,
    /// Live instances (none: the sampler's passes leave the frame).
    pub live: u32,
    /// Bumped whenever an instance row changed.
    pub generation: u64,
}

/// The frame's [`RayEmitters`].
pub const RAY_EMITTERS: helio_core::PayloadContract<RayEmitters> =
    helio_core::PayloadContract::new("ray_emitters");

/// What a shape is ([`EmitterTable::set`]): the geometry it lies in (an id
/// the projection gives the mesh's geometry), the section's index range, the
/// material and the material's revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EmitterShapeKey {
    pub geometry: u128,
    pub first_index: u32,
    pub index_count: u32,
    pub material: u64,
    pub revision: u64,
}

/// The projection's side of [`RAY_EMITTERS`]: stable slots for the emitting
/// sections and their shapes, their CPU rows, and their upload (only what
/// changed). Both meshes projections (the engine world's and the standalone
/// hosts') keep one.
#[derive(Default)]
pub struct EmitterTable {
    instances: Vec<RayEmitter>,
    by_section: HashMap<(u64, u32), u32>,
    /// Each owner's emitting sections.
    by_owner: HashMap<u64, Vec<u32>>,
    free_instances: Vec<u32>,
    shapes: Vec<RayEmitterShape>,
    shape_keys: Vec<Option<EmitterShapeKey>>,
    by_shape: HashMap<EmitterShapeKey, u32>,
    shape_users: Vec<u32>,
    free_shapes: Vec<u32>,
    serial: u32,
    live: u32,
    dirty_instances: Vec<u32>,
    shapes_dirty: bool,
    generation: u64,
    gpu: Option<(wgpu::Buffer, wgpu::Buffer)>,
    published: Option<Arc<RayEmitters>>,
}

impl EmitterTable {
    /// Section `section` of owner `owner` emits from shape `key` (whose row
    /// is `row`, its serial the table's), placed by `transform` (a TLAS row)
    /// in space slot `space`, both faces emitting when `two_sided`, `movable`
    /// when its object may move. Its slot, kept while the section lives.
    #[expect(clippy::too_many_arguments)]
    pub fn set(
        &mut self,
        owner: u64,
        section: u32,
        key: EmitterShapeKey,
        row: RayEmitterShape,
        transform: [f32; 12],
        space: u32,
        two_sided: bool,
        movable: bool,
    ) -> u32 {
        let shape = self.shape(key, row);
        let slot = match self.by_section.get(&(owner, section)) {
            Some(slot) => *slot,
            None => {
                let slot = self.free_instances.pop().unwrap_or_else(|| {
                    self.instances.push(RayEmitter::default());
                    (self.instances.len() - 1) as u32
                });
                self.by_section.insert((owner, section), slot);
                self.by_owner.entry(owner).or_default().push(section);
                self.live += 1;
                slot
            }
        };
        let held = self.instances[slot as usize];
        if held.info & RAY_EMITTER_LIVE != 0 {
            // The shape it held loses a user (it may be this one again).
            self.release_shape(held.shape);
        }
        let info = RAY_EMITTER_LIVE
            | if two_sided { RAY_EMITTER_TWO_SIDED } else { 0 }
            | if movable { RAY_EMITTER_MOVABLE } else { 0 }
            | ((space & 0xff) << RAY_EMITTER_SPACE_SHIFT);
        let fresh = RayEmitter {
            transform: rows(transform),
            shape,
            info,
            _pad: [0; 2],
        };
        if fresh != held {
            self.instances[slot as usize] = fresh;
            self.dirty_instances.push(slot);
        }
        slot
    }

    /// Moves section `section` of `owner` to `transform` (nothing if it is
    /// no emitter).
    pub fn set_transform(&mut self, owner: u64, section: u32, transform: [f32; 12]) {
        if let Some(slot) = self.by_section.get(&(owner, section)) {
            let row = &mut self.instances[*slot as usize];
            let placed = rows(transform);
            if row.transform != placed {
                row.transform = placed;
                self.dirty_instances.push(*slot);
            }
        }
    }

    /// The slot of `owner`'s section `section`, if it emits.
    pub fn slot(&self, owner: u64, section: u32) -> Option<u32> {
        self.by_section.get(&(owner, section)).copied()
    }

    /// Every section of `owner` stops being an emitter.
    pub fn remove_owner(&mut self, owner: u64) {
        self.keep_sections(owner, &[]);
    }

    /// The sections of `owner` not in `keep` stop being emitters.
    pub fn keep_sections(&mut self, owner: u64, keep: &[u32]) {
        let Some(sections) = self.by_owner.get(&owner) else {
            return;
        };
        let gone: Vec<u32> = sections
            .iter()
            .copied()
            .filter(|s| !keep.contains(s))
            .collect();
        for section in gone {
            self.remove(owner, section);
        }
    }

    /// The owners with emitting sections, and their sections.
    pub fn owners(&self) -> impl Iterator<Item = (u64, &[u32])> + '_ {
        self.by_owner.iter().map(|(o, s)| (*o, s.as_slice()))
    }

    /// Section `section` of `owner` stops being an emitter.
    pub fn remove(&mut self, owner: u64, section: u32) {
        let Some(slot) = self.by_section.remove(&(owner, section)) else {
            return;
        };
        if let Some(sections) = self.by_owner.get_mut(&owner) {
            sections.retain(|s| *s != section);
            if sections.is_empty() {
                self.by_owner.remove(&owner);
            }
        }
        let held = self.instances[slot as usize];
        self.release_shape(held.shape);
        self.instances[slot as usize] = RayEmitter::default();
        self.dirty_instances.push(slot);
        self.free_instances.push(slot);
        self.live -= 1;
    }

    /// The owners `keep` says no to stop being emitters (a projection's
    /// rebuild keeps the slots of the sections that still emit).
    pub fn retain_owners(&mut self, mut keep: impl FnMut(u64) -> bool) {
        let gone: Vec<u64> = self
            .by_owner
            .keys()
            .copied()
            .filter(|o| !keep(*o))
            .collect();
        for owner in gone {
            self.remove_owner(owner);
        }
    }

    fn shape(&mut self, key: EmitterShapeKey, row: RayEmitterShape) -> u32 {
        if let Some(&slot) = self.by_shape.get(&key) {
            self.shape_users[slot as usize] += 1;
            // The projection renumbered its programs: the same shape under a
            // new serial, so that its readers take the row again.
            if self.shapes[slot as usize].program != row.program {
                self.serial = self.serial.wrapping_add(1).max(1);
                let held = &mut self.shapes[slot as usize];
                held.program = row.program;
                held.serial = self.serial;
                self.shapes_dirty = true;
            }
            return slot;
        }
        self.serial = self.serial.wrapping_add(1).max(1);
        let slot = self.free_shapes.pop().unwrap_or_else(|| {
            self.shapes.push(RayEmitterShape::default());
            self.shape_keys.push(None);
            self.shape_users.push(0);
            (self.shapes.len() - 1) as u32
        });
        self.shapes[slot as usize] = RayEmitterShape {
            serial: self.serial,
            _pad: 0,
            ..row
        };
        self.shape_keys[slot as usize] = Some(key);
        self.shape_users[slot as usize] = 1;
        self.by_shape.insert(key, slot);
        self.shapes_dirty = true;
        slot
    }

    fn release_shape(&mut self, slot: u32) {
        let users = &mut self.shape_users[slot as usize];
        *users = users.saturating_sub(1);
        if *users == 0 {
            if let Some(key) = self.shape_keys[slot as usize].take() {
                self.by_shape.remove(&key);
            }
            self.shapes[slot as usize] = RayEmitterShape::default();
            self.free_shapes.push(slot);
            self.shapes_dirty = true;
        }
    }

    /// Live emitting sections.
    pub fn live(&self) -> u32 {
        self.live
    }

    /// Uploads what changed since the last call and returns the frame's
    /// payload (`None` while no section emits: nothing to publish).
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<Arc<RayEmitters>> {
        if self.live == 0 {
            self.dirty_instances.clear();
            self.published = None;
            // The buffers stay for the next emitter; their rows are written
            // whole then.
            self.gpu = None;
            self.shapes_dirty = true;
            return None;
        }
        let instance_bytes =
            (self.instances.len().max(1) * std::mem::size_of::<RayEmitter>()) as u64;
        let shape_bytes =
            (self.shapes.len().max(1) * std::mem::size_of::<RayEmitterShape>()) as u64;
        let grow = self
            .gpu
            .as_ref()
            .is_none_or(|(i, s)| i.size() < instance_bytes || s.size() < shape_bytes);
        if grow {
            let make = |label: &str, size: u64| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size.next_power_of_two(),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            self.gpu = Some((
                make("Ray emitters", instance_bytes),
                make("Ray emitter shapes", shape_bytes),
            ));
            self.dirty_instances = (0..self.instances.len() as u32).collect();
            self.shapes_dirty = true;
        }
        let (instances, shapes) = self.gpu.as_ref().expect("made above");
        let changed = !self.dirty_instances.is_empty();
        if changed {
            self.dirty_instances.sort_unstable();
            self.dirty_instances.dedup();
            // Contiguous runs, one write each.
            let mut start = 0;
            while start < self.dirty_instances.len() {
                let mut end = start + 1;
                while end < self.dirty_instances.len()
                    && self.dirty_instances[end] == self.dirty_instances[end - 1] + 1
                {
                    end += 1;
                }
                let first = self.dirty_instances[start] as usize;
                let last = self.dirty_instances[end - 1] as usize;
                queue.write_buffer(
                    instances,
                    (first * std::mem::size_of::<RayEmitter>()) as u64,
                    bytemuck::cast_slice(&self.instances[first..=last]),
                );
                start = end;
            }
            self.dirty_instances.clear();
            self.generation += 1;
        }
        let shapes_changed = std::mem::take(&mut self.shapes_dirty);
        if shapes_changed && !self.shapes.is_empty() {
            queue.write_buffer(shapes, 0, bytemuck::cast_slice(&self.shapes));
        }
        if changed || shapes_changed || self.published.is_none() {
            self.published = Some(Arc::new(RayEmitters {
                instances: instances.clone(),
                shapes_buffer: shapes.clone(),
                shapes: Arc::new(self.shapes.clone()),
                instance_slots: self.instances.len() as u32,
                live: self.live,
                generation: self.generation,
            }));
        }
        self.published.clone()
    }
}

fn rows(m: [f32; 12]) -> [[f32; 4]; 3] {
    [
        [m[0], m[1], m[2], m[3]],
        [m[4], m[5], m[6], m[7]],
        [m[8], m[9], m[10], m[11]],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(material: u64) -> EmitterShapeKey {
        EmitterShapeKey {
            geometry: 7,
            first_index: 0,
            index_count: 6,
            material,
            revision: 0,
        }
    }

    fn row() -> RayEmitterShape {
        RayEmitterShape {
            triangles: 2,
            ..Default::default()
        }
    }

    const ID: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    /// A shape set again after its program was renumbered names the new one,
    /// under a new serial.
    #[test]
    fn a_renumbered_program_reaches_its_shape() {
        let mut table = EmitterTable::default();
        let with = |program| RayEmitterShape { program, ..row() };
        let slot = table.set(1, 0, key(5), with(3), ID, 0, false, false);
        let shape = table.instances[slot as usize].shape as usize;
        let serial = table.shapes[shape].serial;
        table.set(1, 0, key(5), with(1), ID, 0, false, false);
        assert_eq!(table.instances[slot as usize].shape as usize, shape);
        assert_eq!(table.shapes[shape].program, 1);
        assert_ne!(table.shapes[shape].serial, serial);
        assert_eq!(table.shape_users[shape], 1);
    }

    /// A section keeps its slot while it lives; two instances of one shape
    /// share it; a new material is a new shape with a new serial; a freed
    /// slot is reused.
    #[test]
    fn slots_are_stable_and_shapes_shared() {
        let mut table = EmitterTable::default();
        let a = table.set(1, 0, key(5), row(), ID, 0, false, false);
        let b = table.set(2, 0, key(5), row(), ID, 0, false, false);
        assert_ne!(a, b);
        assert_eq!(
            table.instances[a as usize].shape,
            table.instances[b as usize].shape
        );
        assert_eq!(table.live(), 2);
        // Moving keeps the slot.
        let mut moved = ID;
        moved[3] = 4.0;
        table.set_transform(1, 0, moved);
        assert_eq!(table.slot(1, 0), Some(a));
        assert_eq!(table.instances[a as usize].transform[0][3], 4.0);
        // Set again with the same shape: the same slot, the shape's users
        // unchanged.
        assert_eq!(table.set(1, 0, key(5), row(), moved, 0, false, false), a);
        let shape = table.instances[a as usize].shape;
        assert_eq!(table.shape_users[shape as usize], 2);
        // Another material: another shape, another serial.
        let serial = table.shapes[shape as usize].serial;
        table.set(2, 0, key(6), row(), ID, 0, false, false);
        let other = table.instances[b as usize].shape;
        assert_ne!(other, shape);
        assert_ne!(table.shapes[other as usize].serial, serial);
        assert_eq!(table.shape_users[shape as usize], 1);
        // Removing frees the slot for the next section.
        table.remove_owner(1);
        assert_eq!(table.live(), 1);
        assert_eq!(table.set(3, 0, key(6), row(), ID, 0, true, false), a);
        assert_eq!(
            table.instances[a as usize].info,
            RAY_EMITTER_LIVE | RAY_EMITTER_TWO_SIDED
        );
    }
}
