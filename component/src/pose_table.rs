//! The poses of the skinned meshes drawn as virtual geometry
//! ([`helio_mesh_api::SKIN_POSES`], `helio_vg_format::skin`): a row a mesh instance, then the
//! joints' matrices the rows point into. The clusters are posed where they are drawn, so an
//! instance costs its matrices, whatever its triangles.
//!
//! The skin cache owns it (`crate::skin_cache`) and tells it what each instance the frame wants
//! shows, so an instance is in one pose however it is drawn. An instance with a pose of its own
//! has room for two: a new pose is written over the one before the last, and the last stays as
//! the pose the motion vectors start from. A shared pose is held once for all that show it, and
//! has no motion of its own, as in the cache. What a pose costs a frame is therefore one
//! palette's upload when it changed, one row when it stopped, and nothing after.
//!
//! The table is kept here as the GPU has it: growing uploads it whole, and a palette is compared
//! with the one shown, not with a hash of it.

use std::ops::Range;
use std::sync::Arc;

use helio_component::skinning::SharedPose;
use helio_core::BufferHandle;
use helio_vg_format::skin::{JOINT_ROWS, PoseRow};
use pulsar_scenedb::{Entity, World};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::components::{ShownShared, SkeletalMeshComponent, shared_palette};
use crate::skin_cache::Ranges;

/// A row of the table.
type Words = [u32; 4];
const ROW_BYTES: u64 = std::mem::size_of::<Words>() as u64;
/// Frames a pose is kept for after it was last shown, at least; at most twice that.
const KEPT: u64 = 300;

/// An instance the frame shows as clusters.
pub(crate) struct Wanted {
    pub entity: Entity,
    /// It shows a shared pose, not its own.
    pub shares: bool,
}

/// An instance's own pose: two places for one, in turn.
#[derive(Clone, Copy)]
struct Own {
    /// The first of its matrices' rows, counted from the end of the instances' rows.
    first: u32,
    joints: u32,
    /// The second place holds the pose shown.
    second: bool,
    /// The pose changed in the frame before this one.
    moving: bool,
}

impl Own {
    /// Where the pose shown is, or the place beside it.
    fn at(&self, shown: bool) -> u32 {
        self.first + u32::from(self.second == shown) * self.joints * JOINT_ROWS
    }
}

/// A mesh's clusters and a shared pose.
type SharedKey = (u128, u64);

#[derive(Clone, Copy)]
struct Shared {
    first: u32,
    joints: u32,
    /// The frame it was last shown in.
    used: u64,
}

enum Shown {
    Own(Own),
    Shared(SharedKey),
}

struct Instance {
    shown: Shown,
    /// The frame it was last wanted in.
    used: u64,
}

/// See the module docs.
pub(crate) struct PoseTable {
    /// What the buffer holds: the instances' rows, then the matrices.
    table: Vec<Words>,
    /// The instances' rows, by entity row.
    rows: u32,
    /// The free ones of the matrices' rows, counted from the end of the instances' rows.
    ranges: Ranges,
    instances: HashMap<Entity, Instance>,
    shared: HashMap<SharedKey, Shared>,
    frame: u64,
    /// The most rows the device can bind.
    limit: u32,
    warned_full: bool,
    /// Rows written since the last upload.
    stale: Vec<Range<u32>>,
    buffer: Option<wgpu::Buffer>,
    epoch: u64,
    generation: u64,
}

impl PoseTable {
    pub fn new(limits: &wgpu::Limits) -> Self {
        let bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        Self {
            table: Vec::new(),
            rows: 0,
            ranges: Ranges::default(),
            instances: HashMap::default(),
            shared: HashMap::default(),
            frame: 0,
            limit: u32::try_from(bytes / ROW_BYTES).unwrap_or(u32::MAX),
            warned_full: false,
            stale: Vec::new(),
            buffer: None,
            epoch: 0,
            generation: 0,
        }
    }

    /// Show what each of `wanted` shows. `changed`: those whose component was written since the
    /// last call.
    pub fn show(&mut self, world: &World, wanted: &[Wanted], changed: &HashSet<Entity>) {
        self.frame += 1;
        for Wanted { entity, shares } in wanted {
            let Some(mesh) = world.get::<SkeletalMeshComponent>(*entity) else {
                continue;
            };
            let shared = shares.then(|| world.get::<ShownShared>(*entity)).flatten();
            match shared {
                Some(ShownShared(pose)) => self.show_shared(world, *entity, mesh, pose),
                None => {
                    let (now, before) = (&mesh.bone_palette, &mesh.previous_palette);
                    self.show_own(*entity, now, !before.is_empty(), changed.contains(entity));
                }
            }
        }
        if self.frame.is_multiple_of(KEPT) {
            self.drop_unused(KEPT);
        }
    }

    /// `entity` shows `palette`, which it moved to from the pose before if it `moves`.
    fn show_own(&mut self, entity: Entity, palette: &[[[f32; 4]; 4]], moves: bool, changed: bool) {
        let joints = palette.len() as u32;
        let (held, follows) = match self.instances.get(&entity) {
            Some(Instance {
                shown: Shown::Own(own),
                used,
            }) if own.joints == joints => (Some(*own), used + 1 == self.frame),
            _ => (None, false),
        };
        let own = match held {
            // The pose shown the frame before is the one shown now.
            Some(own) if follows && (!changed || self.shows(&own, palette)) => Some(Own {
                moving: false,
                ..own
            })
            .inspect(|still| {
                if own.moving {
                    self.point(entity, still.at(true), still.at(true), joints);
                }
            }),
            Some(own) => {
                let next = Own {
                    second: !own.second,
                    moving: follows && moves,
                    ..own
                };
                self.write(next.at(true), palette);
                let before = next.at(!next.moving);
                self.point(entity, next.at(true), before, joints);
                Some(next)
            }
            None => {
                self.remove(entity);
                self.take(joints * 2).map(|first| {
                    let own = Own {
                        first,
                        joints,
                        second: false,
                        moving: false,
                    };
                    self.write(first, palette);
                    self.point(entity, first, first, joints);
                    own
                })
            }
        };
        if let Some(own) = own {
            let used = self.frame;
            self.instances.insert(
                entity,
                Instance {
                    shown: Shown::Own(own),
                    used,
                },
            );
        }
    }

    fn show_shared(
        &mut self,
        world: &World,
        entity: Entity,
        mesh: &SkeletalMeshComponent,
        pose: &Arc<SharedPose>,
    ) {
        let Some(clusters) = mesh.clusters() else {
            return;
        };
        let key = (clusters.content, pose.id());
        if !self.shared.contains_key(&key) {
            let Some(palette) = shared_palette(world, mesh, pose) else {
                return;
            };
            let joints = palette.joints.len() as u32;
            let Some(first) = self.take(joints) else {
                return;
            };
            self.write(first, &palette.joints);
            self.shared.insert(
                key,
                Shared {
                    first,
                    joints,
                    used: self.frame,
                },
            );
        }
        let used = self.frame;
        let shared = self.shared.get_mut(&key).expect("held or made above");
        shared.used = used;
        let Shared { first, joints, .. } = *shared;
        match self.instances.get_mut(&entity) {
            Some(Instance {
                shown: Shown::Shared(shown),
                used: last,
            }) => {
                let same = std::mem::replace(shown, key) == key;
                *last = used;
                if same {
                    return;
                }
            }
            _ => {
                self.remove(entity);
                self.instances.insert(
                    entity,
                    Instance {
                        shown: Shown::Shared(key),
                        used,
                    },
                );
            }
        }
        self.point(entity, first, first, joints);
    }

    /// `entity` is drawn as clusters no more.
    pub fn remove(&mut self, entity: Entity) {
        let Some(instance) = self.instances.remove(&entity) else {
            return;
        };
        if let Shown::Own(own) = instance.shown {
            self.ranges.give(own.first, own.joints * 2 * JOINT_ROWS);
        }
        self.set_row(entity.index(), PoseRow::default());
    }

    /// Keep only the instances `keep` holds.
    pub fn retain(&mut self, keep: impl Fn(Entity) -> bool) {
        let gone: Vec<Entity> = self
            .instances
            .keys()
            .copied()
            .filter(|e| !keep(*e))
            .collect();
        for entity in gone {
            self.remove(entity);
        }
    }

    /// Drop what was not shown for `frames`; whether there was any.
    fn drop_unused(&mut self, frames: u64) -> bool {
        let old = |used: u64| used + frames < self.frame;
        // An instance is used no later than the shared pose it points at.
        let instances = self.instances.iter().filter(|(_, i)| old(i.used));
        let gone: Vec<Entity> = instances.map(|(entity, _)| *entity).collect();
        let poses = self.shared.iter().filter(|(_, s)| old(s.used));
        let poses: Vec<(SharedKey, Shared)> = poses.map(|(key, s)| (*key, *s)).collect();
        for entity in &gone {
            self.remove(*entity);
        }
        for (key, shared) in &poses {
            self.shared.remove(key);
            self.ranges.give(shared.first, shared.joints * JOINT_ROWS);
        }
        !(gone.is_empty() && poses.is_empty())
    }

    /// Room for `joints` matrices; `None` when the device can bind no more, and the instance is
    /// shown at rest.
    fn take(&mut self, joints: u32) -> Option<u32> {
        let len = joints * JOINT_ROWS;
        if len == 0 {
            return None;
        }
        loop {
            if let Some(first) = self.ranges.take(len) {
                return Some(first);
            }
            let held = self.table.len() as u32 - self.rows;
            // Twice as much each time; the last time, all the device can bind.
            let most = self.limit.saturating_sub(self.rows);
            let grown = (held + len).next_power_of_two().min(most);
            if grown > held {
                self.table
                    .resize((self.rows + grown) as usize, Words::default());
                self.ranges.give(held, grown - held);
            } else if !self.drop_unused(0) {
                self.warn_full();
                return None;
            }
        }
    }

    fn warn_full(&mut self) {
        if !std::mem::replace(&mut self.warned_full, true) {
            tracing::warn!(
                "Meshes: no room for the pose of another skinned mesh drawn as virtual geometry; it draws its rest pose"
            );
        }
    }

    /// Whether `palette` is the pose `own` shows.
    fn shows(&self, own: &Own, palette: &[[[f32; 4]; 4]]) -> bool {
        let first = (self.rows + own.at(true)) as usize;
        let held = self.table[first..].chunks_exact(JOINT_ROWS as usize);
        held.zip(palette)
            .all(|(rows, joint)| rows == joint_rows(joint))
    }

    /// Write `palette` from the matrices' row `first` on.
    fn write(&mut self, first: u32, palette: &[[[f32; 4]; 4]]) {
        let first = self.rows + first;
        let len = palette.len() as u32 * JOINT_ROWS;
        let to = self.table[first as usize..].chunks_exact_mut(JOINT_ROWS as usize);
        for (rows, joint) in to.zip(palette) {
            rows.copy_from_slice(&joint_rows(joint));
        }
        self.stale.push(first..first + len);
    }

    /// Point `entity`'s row at the matrices from `now` and, for the pose before, `before` on.
    fn point(&mut self, entity: Entity, now: u32, before: u32, joints: u32) {
        let index = entity.index();
        if index >= self.rows && !self.grow_rows(index) {
            self.warn_full();
            return;
        }
        let (now, before) = (self.rows + now, self.rows + before);
        self.set_row(
            index,
            PoseRow {
                now,
                before,
                joints,
                _pad: 0,
            },
        );
    }

    /// Have rows up to instance `index`'s: the matrices move up, and the rows with them. False
    /// when the device can bind no more.
    fn grow_rows(&mut self, index: u32) -> bool {
        let more = (index + 1).next_power_of_two() - self.rows;
        if self.table.len() as u64 + u64::from(more) > u64::from(self.limit) {
            return false;
        }
        for row in &mut self.table[..self.rows as usize] {
            let mut pose: PoseRow = bytemuck::cast(*row);
            if pose.joints > 0 {
                (pose.now, pose.before) = (pose.now + more, pose.before + more);
            }
            *row = bytemuck::cast(pose);
        }
        let at = self.rows as usize;
        self.table
            .splice(at..at, std::iter::repeat_n(Words::default(), more as usize));
        self.rows += more;
        // All of it is elsewhere: the buffer is another one's size now and takes it whole.
        self.stale.clear();
        true
    }

    fn set_row(&mut self, index: u32, row: PoseRow) {
        if index < self.rows {
            self.table[index as usize] = bytemuck::cast(row);
            self.stale.push(index..index + 1);
        }
    }

    /// Bring the buffer up to date.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let bytes = self.table.len() as u64 * ROW_BYTES;
        if bytes == 0 {
            return;
        }
        if self
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() != bytes)
        {
            self.stale.clear();
            self.stale.push(0..self.table.len() as u32);
            self.epoch += 1;
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Skinned mesh poses"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        let Some(buffer) = self.buffer.as_ref().filter(|_| !self.stale.is_empty()) else {
            return;
        };
        for part in writes(&mut self.stale) {
            queue.write_buffer(
                buffer,
                u64::from(part.start) * ROW_BYTES,
                bytemuck::cast_slice(&self.table[part.start as usize..part.end as usize]),
            );
        }
        self.stale.clear();
        self.generation += 1;
    }

    /// The buffer, once a pose was shown.
    pub fn handle(&self) -> Option<BufferHandle> {
        self.buffer.as_ref().map(|buffer| BufferHandle {
            buffer: buffer.clone(),
            epoch: self.epoch,
            row_bytes: ROW_BYTES,
            content_generation: self.generation,
        })
    }

    pub fn bytes(&self) -> u64 {
        self.buffer.as_ref().map_or(0, wgpu::Buffer::size)
    }
}

/// The parts to write for `stale`: one where that writes at most twice what changed.
fn writes(stale: &mut [Range<u32>]) -> Vec<Range<u32>> {
    stale.sort_unstable_by_key(|part| part.start);
    let mut parts: Vec<Range<u32>> = Vec::with_capacity(stale.len());
    for part in stale.iter() {
        match parts.last_mut().filter(|last| last.end >= part.start) {
            Some(last) => last.end = last.end.max(part.end),
            None => parts.push(part.clone()),
        }
    }
    let changed: u32 = parts.iter().map(|part| part.end - part.start).sum();
    if let (Some(first), Some(last)) = (parts.first(), parts.last())
        && last.end - first.start <= changed * 2
    {
        return vec![first.start..last.end];
    }
    parts
}

/// A joint's matrix as the table has it.
fn joint_rows(m: &[[f32; 4]; 4]) -> [Words; JOINT_ROWS as usize] {
    std::array::from_fn(|row| std::array::from_fn(|column| m[column][row].to_bits()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(rows: u64) -> PoseTable {
        PoseTable::new(&wgpu::Limits {
            max_storage_buffer_binding_size: rows * ROW_BYTES,
            ..Default::default()
        })
    }

    /// A palette of `joints` matrices, each moving by `by` along x and its index along y.
    fn palette(joints: usize, by: f32) -> Vec<[[f32; 4]; 4]> {
        let m = |j| glam::Mat4::from_translation(glam::Vec3::new(by, j as f32, 0.0));
        (0..joints).map(|j| m(j).to_cols_array_2d()).collect()
    }

    fn entities(count: usize) -> Vec<Entity> {
        let mut world = World::new();
        (0..count).map(|_| world.spawn()).collect()
    }

    impl PoseTable {
        /// A frame that shows each palette on its entity, all of them just written.
        fn frame(&mut self, shown: &[(Entity, &[[[f32; 4]; 4]])]) {
            self.frame += 1;
            for (entity, palette) in shown {
                self.show_own(*entity, palette, true, true);
            }
        }

        /// How far the pose shown and the one before move `entity` along x, read as the
        /// shaders read them; `None` at rest.
        fn moves(&self, entity: Entity) -> Option<[f32; 2]> {
            let row: PoseRow = bytemuck::cast(*self.table.get(entity.index() as usize)?);
            let by = |first: u32| {
                let joints = 0..row.joints;
                let x = joints.map(|j| {
                    let at = (first + j * JOINT_ROWS) as usize;
                    assert_eq!(f32::from_bits(self.table[at + 1][3]), j as f32, "joint {j}");
                    f32::from_bits(self.table[at][3])
                });
                x.fold(None, |a: Option<f32>, b| {
                    assert!(a.is_none_or(|a| a == b), "one pose");
                    Some(b)
                })
            };
            (row.joints > 0).then(|| [by(row.now).unwrap(), by(row.before).unwrap()])
        }
    }

    #[test]
    fn a_pose_moves_from_the_one_shown_before_and_then_stops() {
        let [a, b] = entities(2)[..] else {
            unreachable!()
        };
        let mut t = table(1 << 20);
        let (one, two, three) = (palette(5, 1.0), palette(5, 2.0), palette(5, 3.0));
        t.frame(&[(a, &one), (b, &three)]);
        assert_eq!(t.moves(a), Some([1.0, 1.0]), "a first pose has no motion");
        t.frame(&[(a, &two), (b, &three)]);
        assert_eq!(t.moves(a), Some([2.0, 1.0]));
        assert_eq!(t.moves(b), Some([3.0, 3.0]), "the same pose, written again");
        t.frame(&[(a, &three), (b, &three)]);
        assert_eq!(t.moves(a), Some([3.0, 2.0]));
        t.stale.clear();
        t.frame(&[(a, &three), (b, &three)]);
        assert_eq!(t.moves(a), Some([3.0, 3.0]), "it stopped");
        assert_eq!(t.stale, [a.index()..a.index() + 1], "a row, no matrix");
        t.stale.clear();
        t.frame(&[(a, &three), (b, &three)]);
        assert!(t.stale.is_empty(), "nothing changed");
        // Out of view for a frame: where it was then is not where it was drawn last.
        t.frame(&[(b, &three)]);
        t.frame(&[(a, &one), (b, &three)]);
        assert_eq!(t.moves(a), Some([1.0, 1.0]));
        // Another mesh.
        let other = palette(9, 7.0);
        t.frame(&[(a, &other), (b, &three)]);
        assert_eq!(t.moves(a), Some([7.0, 7.0]));
        assert_eq!(t.moves(b), Some([3.0, 3.0]));
        t.remove(a);
        assert_eq!(t.moves(a), None);
        assert_eq!(t.moves(b), Some([3.0, 3.0]));
    }

    #[test]
    fn the_rows_and_the_matrices_grow_with_what_they_hold() {
        let all = entities(300);
        let mut t = table(1 << 20);
        for (i, entity) in all.iter().enumerate() {
            let shown = palette(1 + i % 7, i as f32);
            t.frame(&[(*entity, &shown)]);
        }
        for (i, entity) in all.iter().enumerate() {
            assert_eq!(t.moves(*entity), Some([i as f32; 2]), "{i}");
        }
        t.retain(|entity| entity.index() % 2 == 0);
        for entity in &all {
            assert_eq!(t.moves(*entity).is_some(), entity.index() % 2 == 0);
        }
        t.retain(|_| false);
        let held = t.table.len() as u32 - t.rows;
        assert_eq!(t.ranges.take(held), Some(0), "all of it was given back");
    }

    #[test]
    fn a_full_table_keeps_what_the_frame_shows() {
        let all = entities(4);
        // The rows of four instances and two poses of eight joints, twice each.
        let mut t = table(4 + 2 * 2 * 8 * u64::from(JOINT_ROWS));
        // The rows first, so that the matrices take the rest.
        t.frame(&[(all[3], &palette(1, 0.0))]);
        t.remove(all[3]);
        let poses: Vec<_> = (0..4).map(|i| palette(8, i as f32)).collect();
        let show = |i: usize| (all[i], &poses[i][..]);
        t.frame(&[show(0), show(1), show(2)]);
        assert_eq!(
            [0, 1, 2].map(|i| t.moves(all[i]).is_some()),
            [true, true, false]
        );
        assert!(t.warned_full);
        // One nobody shows any more makes room.
        t.frame(&[show(1), show(2)]);
        assert_eq!(
            [0, 1, 2].map(|i| t.moves(all[i]).is_some()),
            [false, true, true]
        );
    }

    #[test]
    fn close_parts_are_written_together_and_far_ones_apart() {
        assert_eq!(writes(&mut [8..12, 0..4]), [0..12]);
        assert_eq!(writes(&mut [0..4, 100..104, 4..8]), [0..8, 100..104]);
        assert_eq!(writes(&mut []), [0..0; 0]);
    }
}
