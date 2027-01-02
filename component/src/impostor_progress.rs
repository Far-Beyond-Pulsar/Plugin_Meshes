//! What an unfinished bake has traced, kept so that it carries on instead of
//! starting again after the editor closes, the level changes or the renderer
//! restarts.
//!
//! A folder of segments in the project's atlas cache, each written whole: the
//! batches accepted since the one before, exactly as traced (only covered
//! texels; every other is the empty one). A segment says which atlas it is of,
//! by mesh, options, materials and textures, and one of another atlas is
//! removed. The folder goes once the atlas is saved; what is never finished is
//! trimmed with the rest of the cache ([`crate::impostor_store::CACHE`]).

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use helio_impostor_bake::{Plan, Texel};
use helio_impostor_format::Identity;

const MAGIC: &[u8; 8] = b"PIMPART3";
const HEADER: usize = 8 + 16 + 16 + 4 + 4;
const CHECKSUM: usize = 8;
/// The values of a [`Texel`] that are stored.
const VALUES: usize = 20;
/// A segment is written once it holds this much, or this long after its first
/// batch: what closing the editor can lose.
const SEGMENT_BYTES: usize = 16 << 20;
const SEGMENT_AGE: Duration = Duration::from_secs(2);

/// The progress of one bake. What is pending is written when it is dropped.
pub(crate) struct Checkpoint {
    /// `None`: no project cache, so nothing is kept.
    folder: Option<PathBuf>,
    header: [u8; HEADER],
    texels: u32,
    batch: u32,
    pending: Vec<u8>,
    /// The first texel of the first pending batch, and when it came.
    since: Option<(u32, Instant)>,
}

fn values(t: &Texel) -> [f32; VALUES] {
    let [r, g, b] = t.albedo;
    let [x, y, z] = t.normal;
    [
        r,
        g,
        b,
        t.occlusion,
        x,
        y,
        z,
        t.depth,
        t.coverage,
        t.spread,
        t.roughness,
        t.metallic,
        t.transmission,
        t.emissive[0],
        t.emissive[1],
        t.emissive[2],
        t.through_shift[0],
        t.through_shift[1],
        t.through_shift[2],
        t.directional,
    ]
}

fn texel(v: [f32; VALUES]) -> Texel {
    Texel {
        albedo: [v[0], v[1], v[2]],
        occlusion: v[3],
        normal: [v[4], v[5], v[6]],
        depth: v[7],
        coverage: v[8],
        spread: v[9],
        roughness: v[10],
        metallic: v[11],
        transmission: v[12],
        emissive: [v[13], v[14], v[15]],
        through_shift: [v[16], v[17], v[18]],
        directional: v[19],
    }
}

fn take<'a>(bytes: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
    let (head, rest) = bytes.split_at_checked(count)?;
    *bytes = rest;
    Some(head)
}

fn take_u32(bytes: &mut &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(take(bytes, 4)?.try_into().ok()?))
}

impl Checkpoint {
    /// The progress kept in `folder` of the atlas `identity` names, `texels`
    /// large and traced `batch` texels at a time.
    pub fn new(folder: Option<PathBuf>, identity: Identity, texels: u32, batch: u32) -> Self {
        let mut header = [0; HEADER];
        header[..8].copy_from_slice(MAGIC);
        header[8..24].copy_from_slice(&identity.content.to_le_bytes());
        header[24..40].copy_from_slice(&identity.materials.to_le_bytes());
        header[40..44].copy_from_slice(&texels.to_le_bytes());
        header[44..48].copy_from_slice(&batch.to_le_bytes());
        Self {
            folder,
            header,
            texels,
            batch: batch.max(1),
            pending: Vec::new(),
            since: None,
        }
    }

    /// The batches of the atlas.
    fn batches(&self) -> usize {
        self.texels.div_ceil(self.batch) as usize
    }

    /// Lays what was kept into `sheet` and says which batches it holds.
    pub fn restore(&self, plan: &Plan, sheet: &mut [Texel]) -> Vec<bool> {
        let mut traced = vec![false; self.batches()];
        let Some(folder) = &self.folder else {
            return traced;
        };
        let Ok(entries) = engine_fs::virtual_fs::list_dir(folder) else {
            return traced;
        };
        for entry in entries {
            if entry.is_dir || !entry.name.ends_with(".part") {
                continue;
            }
            let path = folder.join(&entry.name);
            let Ok(bytes) = engine_fs::virtual_fs::read_file(&path) else {
                continue;
            };
            if self
                .restore_segment(&bytes, plan, sheet, &mut traced)
                .is_none()
            {
                // Of another atlas, or damaged: traced again.
                let _ = engine_fs::virtual_fs::delete_path(&path);
            }
        }
        traced
    }

    fn restore_segment(
        &self,
        bytes: &[u8],
        plan: &Plan,
        sheet: &mut [Texel],
        traced: &mut [bool],
    ) -> Option<()> {
        let (body, checksum) = bytes.split_at_checked(bytes.len().checked_sub(CHECKSUM)?)?;
        if twox_hash::XxHash3_64::oneshot(body).to_le_bytes() != checksum {
            return None;
        }
        let mut records = body.strip_prefix(&self.header[..])?;
        while !records.is_empty() {
            let first = take_u32(&mut records)?;
            let count = take_u32(&mut records)?;
            if first % self.batch != 0
                || first >= self.texels
                || count != self.batch.min(self.texels - first)
            {
                return None;
            }
            let covered = take(&mut records, count.div_ceil(8) as usize)?;
            let mut texels = vec![Texel::default(); count as usize];
            for (i, out) in texels.iter_mut().enumerate() {
                if covered[i / 8] & (1 << (i % 8)) == 0 {
                    continue;
                }
                let stored = take(&mut records, VALUES * 4)?;
                *out = texel(std::array::from_fn(|v| {
                    f32::from_le_bytes(std::array::from_fn(|b| stored[v * 4 + b]))
                }));
            }
            // `place` makes the uncovered ones the empty texel.
            plan.place(sheet, first as usize, &texels);
            traced[(first / self.batch) as usize] = true;
        }
        Some(())
    }

    /// Takes the accepted batch from texel `first`.
    pub fn record(&mut self, first: u32, texels: &[Texel]) {
        if self.folder.is_none() {
            return;
        }
        self.since.get_or_insert((first, Instant::now()));
        self.pending.extend(first.to_le_bytes());
        self.pending.extend((texels.len() as u32).to_le_bytes());
        let bitmap = self.pending.len();
        self.pending.resize(bitmap + texels.len().div_ceil(8), 0);
        for (i, t) in texels.iter().enumerate() {
            if t.coverage > 0.0 {
                self.pending[bitmap + i / 8] |= 1 << (i % 8);
                for value in values(t) {
                    self.pending.extend(value.to_le_bytes());
                }
            }
        }
        if self.pending.len() >= SEGMENT_BYTES {
            self.flush();
        }
    }

    /// Writes what has been pending for long enough.
    pub fn tick(&mut self) {
        if self
            .since
            .is_some_and(|(_, at)| at.elapsed() >= SEGMENT_AGE)
        {
            self.flush();
        }
    }

    fn flush(&mut self) {
        let Some((first, _)) = self.since.take() else {
            return;
        };
        let records = std::mem::take(&mut self.pending);
        let Some(folder) = &self.folder else { return };
        let mut bytes = Vec::with_capacity(HEADER + records.len() + CHECKSUM);
        bytes.extend(self.header);
        bytes.extend(records);
        bytes.extend(twox_hash::XxHash3_64::oneshot(&bytes).to_le_bytes());
        let path = folder.join(format!("{first:010}.part"));
        if let Err(error) = engine_fs::virtual_fs::write_file_atomically(&path, &bytes) {
            tracing::warn!(
                "impostor: {} is not written ({error}); an interrupted bake starts again",
                path.display()
            );
            self.folder = None;
        }
    }

    /// The atlas is saved: nothing is left to carry on with.
    pub fn remove(mut self) {
        self.since = None;
        if let Some(folder) = self.folder.take()
            && engine_fs::virtual_fs::exists(&folder).unwrap_or(false)
            && let Err(error) = engine_fs::virtual_fs::delete_path(&folder)
        {
            tracing::warn!("impostor: {} is not removed ({error})", folder.display());
        }
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use helio_impostor_bake::BakeOptions;
    use helio_impostor_format::{ImpostorDesc, ViewMapping};

    fn plan() -> Plan {
        Plan {
            desc: ImpostorDesc {
                mapping: ViewMapping::Sphere,
                grid: 2,
                frame: [4, 4],
                square: 4,
                mips: 2,
                center: Vec3::ZERO,
                radius: 1.0,
                bounds_min: Vec3::NEG_ONE,
                bounds_max: Vec3::ONE,
                emissive: 0.0,
                light_through: Default::default(),
            },
            options: BakeOptions::default(),
            views: vec![[Vec3::Z, Vec3::X, Vec3::Y]; 4],
        }
    }

    const BATCH: u32 = 10;

    fn identity() -> Identity {
        Identity {
            content: 1,
            shape: 2,
            materials: 3,
        }
    }

    /// Every third texel is uncovered.
    fn traced() -> Vec<Texel> {
        (0..plan().texels())
            .map(|i| {
                let v = i as f32 / 64.0;
                let coverage = (i % 3) as f32 / 2.0;
                texel([
                    v, 0.5, 0.25, v, 0.0, 1.0, 0.0, -v, coverage, 1.0, v, 0.0, v, v, 2.0, 0.0, -v,
                    v, 0.0, v,
                ])
            })
            .collect()
    }

    fn checkpoint(folder: &std::path::Path, identity: Identity) -> Checkpoint {
        Checkpoint::new(Some(folder.into()), identity, plan().texels() as u32, BATCH)
    }

    fn record(into: &mut Checkpoint, batch: usize) {
        let all = traced();
        let first = batch * BATCH as usize;
        let end = (first + BATCH as usize).min(all.len());
        into.record(first as u32, &all[first..end]);
    }

    #[test]
    fn an_interrupted_bake_resumes_into_the_same_atlas() {
        let folder = tempfile::tempdir().unwrap();
        let plan = plan();
        let mut whole = plan.sheet();
        plan.place(&mut whole, 0, &traced());

        // Out of order, with the last, short batch, then dropped unfinished.
        let mut first = checkpoint(folder.path(), identity());
        for batch in [2, 0, 6] {
            record(&mut first, batch);
        }
        drop(first);

        let mut second = checkpoint(folder.path(), identity());
        let mut sheet = plan.sheet();
        let held = second.restore(&plan, &mut sheet);
        assert_eq!(held, [true, false, true, false, false, false, true]);
        let all = traced();
        for (batch, _) in held.iter().enumerate().filter(|(_, held)| !**held) {
            let first = batch * BATCH as usize;
            let end = (first + BATCH as usize).min(all.len());
            plan.place(&mut sheet, first, &all[first..end]);
            record(&mut second, batch);
        }
        assert_eq!(sheet, whole);
        let (resumed, uninterrupted) = (plan.finish(sheet), plan.finish(whole));
        assert_eq!(resumed.levels, uninterrupted.levels);

        // Interrupted twice: both runs' segments count.
        drop(second);
        let third = checkpoint(folder.path(), identity());
        assert_eq!(third.restore(&plan, &mut plan.sheet()), [true; 7]);
        third.remove();
        assert!(!folder.path().exists());
    }

    #[test]
    fn another_atlas_or_a_damaged_segment_is_not_resumed() {
        let folder = tempfile::tempdir().unwrap();
        let plan = plan();
        let write = || {
            let mut kept = checkpoint(folder.path(), identity());
            record(&mut kept, 1);
        };
        let held = |identity| {
            let mut sheet = plan.sheet();
            let held = checkpoint(folder.path(), identity).restore(&plan, &mut sheet);
            (held.contains(&true), sheet)
        };

        write();
        let repainted = Identity {
            materials: 4,
            ..identity()
        };
        assert_eq!(held(repainted), (false, plan.sheet()));
        assert!(!held(identity()).0, "the stale segment was removed");

        write();
        let segment = folder.path().join("0000000010.part");
        let mut bytes = engine_fs::virtual_fs::read_file(&segment).unwrap();
        bytes[HEADER + 12] ^= 1;
        engine_fs::virtual_fs::write_file(&segment, &bytes).unwrap();
        assert_eq!(held(identity()), (false, plan.sheet()));
    }
}
