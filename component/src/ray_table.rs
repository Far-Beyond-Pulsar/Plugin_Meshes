//! What the shaders read of the traced meshes beside the TLAS
//! (`ray_scene`): each instance's surface rows, its sheet tint for the sun's
//! rays, and the counts that follow from them.
//!
//! An instance's rows keep their place while it is traced (its custom data
//! names the first), so an instance joining or leaving costs its own rows,
//! not the whole table: what changed is listed for the upload.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use helio_mats::{MaterialProgram, MaterialPrograms};
use helio_mesh_api::{RAY_INSTANCE_GROUND, RAY_INSTANCE_MASKED, RAY_SPACE_SLOTS, RayInstance};

/// The programs the traced meshes' rows name (`RAY_PROGRAMS`), those in use
/// alone. A program no row names any more is released
/// ([`Self::release_unused`]): a material since repaired or removed neither
/// counts against the programs an evaluation takes nor keeps an exact stream
/// waiting for it.
#[derive(Default)]
pub(crate) struct RayPrograms {
    list: Arc<MaterialPrograms>,
    /// Rows naming each index (past its end: none).
    uses: Vec<u32>,
    /// Some program past the table-driven one may have no row left.
    unused: bool,
}

impl RayPrograms {
    pub(crate) fn list(&self) -> &Arc<MaterialPrograms> {
        &self.list
    }

    /// `program`'s index, for one more row naming it.
    pub(crate) fn acquire(&mut self, program: MaterialProgram) -> u32 {
        let found = self.list.programs().iter().position(|p| *p == program);
        let index = match found {
            Some(index) => index,
            None => Arc::make_mut(&mut self.list).index(program) as usize,
        };
        if self.uses.len() <= index {
            self.uses.resize(index + 1, 0);
        }
        self.uses[index] += 1;
        index as u32
    }

    /// One row naming `index` is gone.
    pub(crate) fn release(&mut self, index: u32) {
        if let Some(uses) = self.uses.get_mut(index as usize) {
            *uses = uses.saturating_sub(1);
            self.unused |= *uses == 0 && index != 0;
        }
    }

    /// Drops the programs no row names, if there are any: then each old
    /// index's new one (a dropped program's: the table-driven one's), for
    /// whoever holds an index to follow.
    pub(crate) fn release_unused(&mut self) -> Option<Vec<u32>> {
        if !std::mem::take(&mut self.unused) {
            return None;
        }
        let mut list = MaterialPrograms::default();
        let mut uses = vec![self.uses.first().copied().unwrap_or(0)];
        let remap: Vec<u32> = self
            .list
            .programs()
            .iter()
            .enumerate()
            .map(|(old, program)| {
                let rows = self.uses.get(old).copied().unwrap_or(0);
                if old == 0 || rows == 0 {
                    return 0;
                }
                uses.push(rows);
                list.index(*program)
            })
            .collect();
        if list.programs().len() == self.list.programs().len() {
            return None;
        }
        self.list = Arc::new(list);
        self.uses = uses;
        Some(remap)
    }
}

pub(crate) struct RayTable {
    rows: Vec<RayInstance>,
    /// Freed places, by how many rows they hold.
    free: HashMap<usize, Vec<u32>>,
    /// Rows of traced instances.
    live: usize,
    ground: u32,
    /// By TLAS slot (`helio_frame_api::rays::RAY_TRANSMISSION`); zero: opaque.
    tints: Vec<[f32; 4]>,
    /// Slots whose tint is not zero.
    glass: usize,
    /// Traced instances of each coordinate space slot.
    spaces: [u32; RAY_SPACE_SLOTS],
    changed_rows: Vec<usize>,
    changed_tints: Vec<usize>,
}

impl Default for RayTable {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            free: HashMap::new(),
            live: 0,
            ground: 0,
            tints: Vec::new(),
            glass: 0,
            spaces: [0; RAY_SPACE_SLOTS],
            changed_rows: Vec::new(),
            changed_tints: Vec::new(),
        }
    }
}

/// How an instance of `rows` tints the sun: one whose non-opaque segments are
/// all glass lets it through by the darkest of its glass; any other instance
/// is opaque to it (a cut-out stops the sun).
fn tint(rows: &[RayInstance]) -> [f32; 4] {
    if rows.iter().any(|row| row.flags & RAY_INSTANCE_MASKED != 0) {
        return [0.0; 4];
    }
    let darkest = rows
        .iter()
        .map(|row| row.transmission)
        .filter(|t| t.iter().any(|c| *c > 0.0))
        .reduce(|a, t| [a[0].min(t[0]), a[1].min(t[1]), a[2].min(t[2])]);
    darkest.map_or([0.0; 4], |t| [t[0], t[1], t[2], 0.0])
}

fn space_index(space: u32) -> usize {
    (space as usize).min(RAY_SPACE_SLOTS - 1)
}

fn ground_in(rows: &[RayInstance]) -> u32 {
    rows.iter()
        .filter(|row| row.flags & RAY_INSTANCE_GROUND != 0)
        .count() as u32
}

impl RayTable {
    /// An instance joins as the last TLAS slot: its first row.
    pub(crate) fn add(&mut self, rows: &[RayInstance], space: u32) -> u32 {
        let slot = self.tints.len();
        let first = match self.free.get_mut(&rows.len()).and_then(Vec::pop) {
            Some(first) => first as usize,
            None => {
                let first = self.rows.len();
                self.rows
                    .resize(first + rows.len(), bytemuck::Zeroable::zeroed());
                first
            }
        };
        for (at, row) in (first..).zip(rows) {
            self.rows[at] = RayInstance {
                instance: slot as u32,
                ..*row
            };
            self.changed_rows.push(at);
        }
        self.live += rows.len();
        self.ground += ground_in(rows);
        self.spaces[space_index(space)] += 1;
        let tint = tint(rows);
        self.glass += usize::from(tint != [0.0; 4]);
        self.tints.push(tint);
        self.changed_tints.push(slot);
        first as u32
    }

    /// The instance of TLAS slot `slot` leaves, its `count` rows from `first`;
    /// the last slot's instance moves into `slot` ([`Self::renumber`]).
    pub(crate) fn remove(&mut self, slot: usize, first: u32, count: usize, space: u32) {
        let rows = &self.rows[first as usize..first as usize + count];
        self.ground -= ground_in(rows);
        self.live -= count;
        self.free.entry(count).or_default().push(first);
        self.spaces[space_index(space)] -= 1;
        let tint = self.tints.swap_remove(slot);
        self.glass -= usize::from(tint != [0.0; 4]);
        if slot < self.tints.len() {
            self.changed_tints.push(slot);
        }
    }

    /// The `count` rows from `first` are of the instance now in `slot`.
    pub(crate) fn renumber(&mut self, slot: usize, first: u32, count: usize) {
        for at in first as usize..first as usize + count {
            self.rows[at].instance = slot as u32;
            self.changed_rows.push(at);
        }
    }

    /// The `count` rows from `first` read their vertices from `skinned_vertex`
    /// of the skin cache now.
    pub(crate) fn repose(&mut self, first: u32, count: usize, skinned_vertex: u32) {
        for at in first as usize..first as usize + count {
            self.rows[at].skinned_vertex = skinned_vertex;
            self.changed_rows.push(at);
        }
    }

    /// The programs were renumbered ([`RayPrograms::release_unused`]): every
    /// row follows, `remap[old]` its new index.
    pub(crate) fn remap_programs(&mut self, remap: &[u32]) {
        for (at, row) in self.rows.iter_mut().enumerate() {
            let program = remap.get(row.program as usize).copied().unwrap_or(0);
            if row.program != program {
                row.program = program;
                self.changed_rows.push(at);
            }
        }
    }

    /// Every row, those of freed places included.
    pub(crate) fn rows(&self) -> &[RayInstance] {
        &self.rows
    }

    pub(crate) fn tints(&self) -> &[[f32; 4]] {
        &self.tints
    }

    /// Rows of traced instances.
    pub(crate) fn live(&self) -> usize {
        self.live
    }

    pub(crate) fn ground(&self) -> u32 {
        self.ground
    }

    pub(crate) fn any_glass(&self) -> bool {
        self.glass > 0
    }

    /// The coordinate spaces some traced instance is authored in.
    pub(crate) fn spaces(&self) -> impl Iterator<Item = u32> + '_ {
        (0..)
            .zip(&self.spaces)
            .filter(|(_, instances)| **instances > 0)
            .map(|(space, _)| space)
    }

    /// The runs of rows, and of tint slots, written since the last call.
    pub(crate) fn take_changed(&mut self) -> (Vec<Range<usize>>, Vec<Range<usize>>) {
        let rows = runs(&mut self.changed_rows, self.rows.len());
        let tints = runs(&mut self.changed_tints, self.tints.len());
        (rows, tints)
    }
}

/// Unchanged entries a run reaches over rather than start another upload: the
/// CPU copy is current for them too, and a write costs more than they do.
const RUN_GAP: usize = 64;

/// The runs to upload for the indices under `len` in `changed`, which is left
/// empty.
pub(crate) fn runs(changed: &mut Vec<usize>, len: usize) -> Vec<Range<usize>> {
    changed.retain(|&at| at < len);
    changed.sort_unstable();
    changed.dedup();
    let mut runs: Vec<Range<usize>> = Vec::new();
    for &at in changed.iter() {
        match runs.last_mut() {
            Some(run) if at <= run.end + RUN_GAP => run.end = at + 1,
            _ => runs.push(at..at + 1),
        }
    }
    changed.clear();
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(count: usize, flags: u32, glass: f32) -> Vec<RayInstance> {
        let mut row: RayInstance = bytemuck::Zeroable::zeroed();
        row.flags = flags;
        row.transmission = [glass; 3];
        vec![row; count]
    }

    /// An instance leaving moves nobody's rows: the one that takes its slot is
    /// renumbered where it is, and the freed place is used again.
    #[test]
    fn rows_keep_their_place_and_freed_ones_are_reused() {
        let mut table = RayTable::default();
        let a = table.add(&rows(2, 0, 0.0), 0);
        let b = table.add(&rows(1, RAY_INSTANCE_GROUND, 0.0), 0);
        let c = table.add(&rows(2, 0, 0.5), 3);
        assert_eq!((a, b, c), (0, 2, 3));
        table.take_changed();

        // Slot 0 leaves; the last slot's instance (c) takes it.
        table.remove(0, a, 2, 0);
        table.renumber(0, c, 2);
        assert_eq!(table.take_changed(), (vec![3..5], vec![0..1]));
        assert_eq!(table.rows()[3].instance, 0);
        assert_eq!(table.rows()[2].instance, 1);
        assert_eq!(table.live(), 3);
        assert_eq!(table.ground(), 1);
        assert!(table.any_glass());
        assert_eq!(table.spaces().collect::<Vec<_>>(), [0, 3]);

        assert_eq!(table.add(&rows(2, 0, 0.0), 0), a);
        assert_eq!(table.rows().len(), 5);

        table.remove(0, c, 2, 3);
        assert!(!table.any_glass());
        assert_eq!(table.spaces().collect::<Vec<_>>(), [0]);
    }

    #[test]
    fn neighbouring_indices_make_one_run() {
        let mut changed = vec![7, 1, 2, 3, 2, 500, 900];
        assert_eq!(runs(&mut changed, 900), [1..8, 500..501]);
        assert!(changed.is_empty());
    }
}

#[cfg(test)]
mod program_tests {
    use super::*;
    use helio_frame_api::rays::stream::{SurfaceDetail, TracerId};
    use helio_pass_mesh_rays::{HitPrograms, MeshHitSurfaces, Unevaluated};

    fn graph(graph_hash: u64) -> MaterialProgram {
        MaterialProgram {
            template: 0,
            graph_hash,
        }
    }

    /// A program no row names any more leaves the list, and the rows follow.
    #[test]
    fn an_unused_program_is_released_and_the_rows_follow() {
        let (old, new) = (graph(1), graph(2));
        let mut programs = RayPrograms::default();
        assert_eq!(programs.acquire(MaterialProgram::TABLE), 0);
        let row = programs.acquire(old);
        let shared = programs.acquire(old);
        assert_eq!((row, shared), (1, 1));
        // One of its two rows gone: it stays.
        programs.release(row);
        assert_eq!(programs.release_unused(), None);
        // Its material replaced: released, the new one takes its place.
        programs.release(shared);
        let repaired = programs.acquire(new);
        let remap = programs.release_unused().expect("a program left");
        assert_eq!(remap, [0, 0, 1]);
        assert_eq!(programs.list().programs(), [MaterialProgram::TABLE, new]);

        let mut table = RayTable::default();
        let rows = [RayInstance {
            program: repaired,
            ..bytemuck::Zeroable::zeroed()
        }];
        let first = table.add(&rows, 0) as usize;
        table.remap_programs(&remap);
        assert_eq!(table.rows()[first].program, 1);
        // The row's index still releases its program.
        programs.release(1);
        assert_eq!(programs.release_unused(), Some(vec![0, 0]));
        assert_eq!(programs.list().programs(), [MaterialProgram::TABLE]);
    }

    /// A material graph that does not compile holds an exact evaluation (the
    /// reference path tracer's) until the material is repaired: its program
    /// is released with the rows that named it.
    #[test]
    fn a_repaired_material_ends_the_hold_of_its_broken_program() {
        let Some((device, queue)) = device() else {
            use std::io::Write;
            // Not `eprintln!`: the harness captures it, and a skip must show.
            let _ = writeln!(
                std::io::stderr(),
                "SKIPPED (no GPU adapter): a_repaired_material_ends_the_hold_of_its_broken_program"
            );
            return;
        };
        let (broken, repaired) = (graph(0x2224_0b0b), graph(0x2224_900d));
        helio_mats::register_graph_source(broken.graph_hash, "not a material graph".into());
        helio_mats::register_graph_source(repaired.graph_hash, String::new());
        let hit_programs = Arc::new(HitPrograms::new(&device, &queue, None));
        let mut surfaces = MeshHitSurfaces::new(
            &device,
            hit_programs.clone(),
            SurfaceDetail::Full,
            TracerId(1),
        )
        .exact();
        let mut evaluate = |programs: &RayPrograms| {
            let write = |buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]| {
                queue.write_buffer(buffer, offset, bytes)
            };
            // Asked, compiled (a test has no frames to wait over), asked.
            surfaces.set_programs(&device, Some(programs.list()), write);
            hit_programs.wait();
            surfaces.set_programs(&device, Some(programs.list()), write)
        };

        let mut programs = RayPrograms::default();
        let row = programs.acquire(broken);
        assert!(matches!(evaluate(&programs), Some(Unevaluated::Never(_))));

        // The repair is a new program; the mesh is traced again with it.
        programs.release(row);
        programs.acquire(repaired);
        // Until the old one is released it still holds.
        assert!(matches!(evaluate(&programs), Some(Unevaluated::Never(_))));
        programs.release_unused().expect("the broken program left");
        assert_eq!(evaluate(&programs), None);
    }

    /// A device as the material table is bound on it (none without an
    /// adapter).
    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let limits = adapter.limits();
        let bindless = adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: bindless,
            required_limits: wgpu::Limits {
                max_buffer_size: limits.max_buffer_size.min(u32::MAX as u64),
                ..limits
            },
            ..Default::default()
        }))
        .ok()
    }
}
