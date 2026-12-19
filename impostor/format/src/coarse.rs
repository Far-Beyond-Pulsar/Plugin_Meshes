//! The march's empty-space skip: per view and per marched level, a coarse grid
//! of the depths a march sample can read (`.agents/IMPOSTOR_HULL_PLAN.md`,
//! "As built: the coarse depth skip").
//!
//! A march samples the depth map at fixed steps along its ray
//! (`impostor_march.wgsl`, `helio_impostor_bake::reference`). A sample is solid
//! when its bilinear coverage is above 0.02 and its depth lies in the shell
//! behind the bilinear depth. A grid cell holds the least and the greatest
//! depth any such sample inside the cell can read, or that none can be
//! covered. A march looks the cell of a sample up, and when the ray's depths
//! across the cell lie wholly outside `[least - shell, greatest]`, every
//! sample the ray takes inside the cell is known not to be solid without
//! reading the map. The samples themselves, and what is done with a solid
//! one, are untouched: the march takes a subset of the reads it took before
//! and decides the same.
//!
//! Two grids a level: fine cells of [`COARSE_CELL`] texels of that level, and
//! top cells of [`COARSE_TOP`] fine cells a side (the union of their cells),
//! which let a ray that passes the crown at a distance be dismissed in one or
//! two lookups. Each level's grids are made from that level's own texels, as
//! stored: block compression encodes every level on its own, so a level's
//! texels are not bounded by another's.
//!
//! What makes a cell conservative:
//!
//! * A sample at `p` (level texels) reads the texels `floor(p - 0.5)` and the
//!   next, kept inside the frame. A cell covers every such pair for `p` up to
//!   [`COARSE_REACH`] texels outside the cell, while the walk only claims a
//!   ray inside [`COARSE_GUARD`] texels of it: the difference absorbs the
//!   rounding of the ray's position and of the sampler's weights.
//! * A texel is given as the whole numbers of 255 around its exact value
//!   ([`DepthTexel`]), so a decoder that keeps more bits than eight reads
//!   inside them; the walk adds [`COARSE_DEPTH_SLACK`] either side.
//! * A pair of texels counts when any of its texels may be covered
//!   ([`DepthTexel::covered`]), and then every texel of it bounds the depth,
//!   covered or not: the filter blends them all.

use crate::{Impostor, ImpostorDesc, MAP_DEPTH};
use glam::Vec3;

/// Texels (of the level marched) a side of a fine cell.
pub const COARSE_CELL: u32 = 8;
/// Fine cells a side of a top cell (`IMPOSTOR_COARSE_TOP` of the shader).
pub const COARSE_TOP: u32 = 4;
/// Texels past a cell's edge whose samples the cell's bounds still cover.
pub const COARSE_REACH: u32 = 1;
/// Texels past a cell's edge up to which the walk takes a ray to be in the
/// cell (`IMPOSTOR_COARSE_GUARD`): half of what the bounds cover.
pub const COARSE_GUARD: f32 = 0.25;
/// Depth (radii) added either side of a cell's bounds by the walk
/// (`IMPOSTOR_COARSE_SLACK`): half a level of 255.
pub const COARSE_DEPTH_SLACK: f32 = 0.004;
/// A cell no sample of which can be covered: least above greatest.
const EMPTY: u16 = 0x00ff;

/// One texel of a depth map as a march can read it: its red (depth) between
/// `lo` and `hi` of 255, and whether its green (coverage) can exceed the
/// march's 0.02.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthTexel {
    pub lo: u8,
    pub hi: u8,
    pub covered: bool,
}

impl DepthTexel {
    /// A texel whose exact red is between `lo` and `hi` of 255 and whose
    /// exact green is at most `coverage` of 255. Covered from 5: the march
    /// needs more than 5.1, and half a level is left to the decoder.
    pub fn new(lo: u8, hi: u8, coverage: u8) -> Self {
        Self {
            lo,
            hi,
            covered: coverage >= 5,
        }
    }
}

/// The grids of an atlas, as the march binds them (`impostor_coarse`).
///
/// `words`: two a level of the atlas (where its fine grid and its top grid
/// start, 0: the level has none), then the grids. A grid holds, view after
/// view (`cell.y * grid + cell.x`), rows of cells going up the frame; a cell
/// is 16 bits (least depth in the low byte, greatest in the high, of 255),
/// two cells a word, the first in the low half.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoarseDepth {
    /// Texels a side of a fine cell.
    pub cell: u32,
    pub words: Vec<u32>,
}

/// What a lookup says of the ray from the sample at `t`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Skip {
    /// The ray stays in the looked-up cell up to here.
    pub until: f32,
    /// No sample from `t` to `until` is solid.
    pub free: bool,
}

/// Cells across and up one view of a grid whose cells are `side` texels.
fn cells(desc: &ImpostorDesc, level: u32, side: u32) -> [u32; 2] {
    [
        (desc.frame[0] >> level).div_ceil(side),
        (desc.frame[1] >> level).div_ceil(side),
    ]
}

/// Words of a grid of `cells` a view.
fn grid_words(desc: &ImpostorDesc, cells: [u32; 2]) -> u64 {
    (u64::from(desc.grid * desc.grid) * u64::from(cells[0]) * u64::from(cells[1])).div_ceil(2)
}

fn put(words: &mut [u32], base: usize, index: usize, cell: u16) {
    let word = &mut words[base + index / 2];
    let shift = (index & 1) * 16;
    *word = (*word & !(0xffff << shift)) | (u32::from(cell) << shift);
}

fn get(words: &[u32], base: usize, index: usize) -> u16 {
    // A grid past the buffer's end reads as the GPU reads it: clamped.
    let word = words.get(base + index / 2).copied().unwrap_or(0);
    (word >> ((index & 1) * 16)) as u16
}

/// Least and greatest of `row` over the windows of `side` items and
/// [`COARSE_REACH`] more either side, one window a cell.
fn windows(row: &[(u8, u8)], side: usize, out: &mut Vec<(u8, u8)>) {
    let reach = COARSE_REACH as usize;
    for cell in 0..row.len().div_ceil(side) {
        // The pairs `floor(p - 0.5)` of the samples `p` within the reach.
        let first = (cell * side).saturating_sub(reach);
        let last = ((cell + 1) * side).min(row.len() - 1);
        out.push(
            row[first..=last]
                .iter()
                .fold((u8::MAX, 0), |a, b| (a.0.min(b.0), a.1.max(b.1))),
        );
    }
}

impl CoarseDepth {
    /// The grids of the first `levels` levels of an atlas of `desc`.
    /// `texels(level, cell, out)` fills `out` with view `cell`'s texels of
    /// `level`, rows going up the frame.
    pub fn build(
        desc: &ImpostorDesc,
        levels: u32,
        mut texels: impl FnMut(u32, [u32; 2], &mut Vec<DepthTexel>),
    ) -> Self {
        let side = COARSE_CELL;
        let header = 2 * desc.mips as usize;
        let mut words = vec![0u32; header];
        let mut view = Vec::new();
        let mut pairs: Vec<(u8, u8)> = Vec::new();
        let mut across: Vec<(u8, u8)> = Vec::new();
        let mut column: Vec<(u8, u8)> = Vec::new();
        let mut reduced: Vec<(u8, u8)> = Vec::new();
        for level in 0..levels.min(desc.mips) {
            let (fw, fh) = ((desc.frame[0] >> level) as usize, (desc.frame[1] >> level) as usize);
            if fw == 0 || fh == 0 {
                break;
            }
            let fine = cells(desc, level, side);
            let top = cells(desc, level, side * COARSE_TOP);
            let fine_base = words.len();
            let top_base = fine_base + grid_words(desc, fine) as usize;
            words.resize(top_base + grid_words(desc, top) as usize, 0);
            words[2 * level as usize] = fine_base as u32;
            words[2 * level as usize + 1] = top_base as u32;
            let (cw, ch) = (fine[0] as usize, fine[1] as usize);
            let (tw, th) = (top[0] as usize, top[1] as usize);
            for v in 0..desc.grid * desc.grid {
                view.clear();
                texels(level, [v % desc.grid, v / desc.grid], &mut view);
                assert_eq!(view.len(), fw * fh, "a view's texels");
                // What a bilinear read of the pair of texels at (x, y) and the next ones can return.
                pairs.clear();
                for y in 0..fh {
                    let y1 = (y + 1).min(fh - 1);
                    for x in 0..fw {
                        let x1 = (x + 1).min(fw - 1);
                        let four = [view[y * fw + x], view[y * fw + x1], view[y1 * fw + x], view[y1 * fw + x1]];
                        pairs.push(if four.iter().any(|t| t.covered) {
                            four.iter().fold((u8::MAX, 0), |a, t| (a.0.min(t.lo), a.1.max(t.hi)))
                        } else {
                            (u8::MAX, 0)
                        });
                    }
                }
                // Across each row, then up each column of the result.
                across.clear();
                for row in pairs.chunks_exact(fw) {
                    windows(row, side as usize, &mut across);
                }
                let fine_at = v as usize * cw * ch;
                for cx in 0..cw {
                    column.clear();
                    column.extend((0..fh).map(|y| across[y * cw + cx]));
                    reduced.clear();
                    windows(&column, side as usize, &mut reduced);
                    for (cy, &(lo, hi)) in reduced.iter().enumerate() {
                        let cell = if lo > hi { EMPTY } else { u16::from(lo) | u16::from(hi) << 8 };
                        put(&mut words, fine_base, fine_at + cy * cw + cx, cell);
                    }
                }
                let top_at = v as usize * tw * th;
                for ty in 0..th {
                    for tx in 0..tw {
                        let (mut lo, mut hi) = (u8::MAX, 0u8);
                        for cy in ty * COARSE_TOP as usize..((ty + 1) * COARSE_TOP as usize).min(ch) {
                            for cx in tx * COARSE_TOP as usize..((tx + 1) * COARSE_TOP as usize).min(cw) {
                                let cell = get(&words, fine_base, fine_at + cy * cw + cx);
                                lo = lo.min(cell as u8);
                                hi = hi.max((cell >> 8) as u8);
                            }
                        }
                        let cell = if lo > hi { EMPTY } else { u16::from(lo) | u16::from(hi) << 8 };
                        put(&mut words, top_base, top_at + ty * tw + tx, cell);
                    }
                }
            }
        }
        Self { cell: side, words }
    }

    /// The grids of an atlas held as RGBA8, whose texels are exact.
    pub fn of(impostor: &Impostor) -> Self {
        let desc = &impostor.desc;
        Self::build(desc, impostor.levels.len() as u32, |level, cell, out| {
            let (fw, fh) = ((desc.frame[0] >> level) as usize, (desc.frame[1] >> level) as usize);
            let width = desc.grid as usize * fw;
            let map = &impostor.levels[level as usize][MAP_DEPTH];
            for y in cell[1] as usize * fh..(cell[1] as usize + 1) * fh {
                let row = &map[y * width + cell[0] as usize * fw..][..fw];
                out.extend(row.iter().map(|t| DepthTexel::new(t[0], t[0], t[1])));
            }
        })
    }

    /// Stored `words` as the grids of an atlas of `desc`, refused unless
    /// their cell size is [`COARSE_CELL`] and their size and where each
    /// level's grids start are what the shape says.
    pub fn from_words(desc: &ImpostorDesc, cell: u32, words: Vec<u32>) -> Result<Self, String> {
        // The cell size is part of what the grids mean; the shape cannot tell two apart.
        if cell != COARSE_CELL {
            return Err(format!("a skip grid of {cell} texel cells, not {COARSE_CELL}"));
        }
        let header = 2 * u64::from(desc.mips);
        if (words.len() as u64) < header {
            return Err("the skip grid is shorter than its header".into());
        }
        let mut at = header;
        let mut ended = false;
        for level in 0..desc.mips {
            let (fine, top) = (words[2 * level as usize], words[2 * level as usize + 1]);
            if fine == 0 && top == 0 {
                ended = true;
                continue;
            }
            let fine_words = grid_words(desc, cells(desc, level, cell));
            let top_words = grid_words(desc, cells(desc, level, cell * COARSE_TOP));
            if ended || u64::from(fine) != at || u64::from(top) != at + fine_words {
                return Err(format!("the skip grid of level {level} is not where its shape says"));
            }
            at += fine_words + top_words;
        }
        if at != words.len() as u64 {
            return Err("the skip grid is not the size its shape says".into());
        }
        Ok(Self { cell, words })
    }

    /// Bytes of the grids.
    pub fn bytes(&self) -> u64 {
        self.words.len() as u64 * 4
    }

    /// Where `level`'s fine and top grids start; `None`: the level has none.
    pub fn grids(&self, level: u32) -> Option<(u32, u32)> {
        let fine = *self.words.get(2 * level as usize)?;
        let top = *self.words.get(2 * level as usize + 1)?;
        (fine != 0).then_some((fine, top))
    }

    /// `impostor_coarse_test` of the shader, operation for operation: the
    /// grid at `base` of cells `side` texels, asked about the sample at `t`
    /// of the frame-space ray `start + step * t` (inside the frame) of view
    /// `view` at `level`, whose march ends at `t1` and takes `shell` behind a
    /// depth as solid.
    #[allow(clippy::too_many_arguments)]
    pub fn test(
        &self,
        desc: &ImpostorDesc,
        level: u32,
        view: [u32; 2],
        base: u32,
        side: u32,
        start: Vec3,
        step: Vec3,
        t: f32,
        t1: f32,
        shell: f32,
    ) -> Skip {
        let texels = [desc.frame[0] >> level, desc.frame[1] >> level];
        let cells = [texels[0].div_ceil(side), texels[1].div_ceil(side)];
        let s = start + step * t;
        let mut until = f32::INFINITY;
        let mut at = [0u32; 2];
        for axis in 0..2 {
            let size = texels[axis] as f32;
            at[axis] = ((s[axis] * size / side as f32) as u32).min(cells[axis] - 1);
            let lo = (at[axis] as f32 * side as f32 - COARSE_GUARD) / size;
            let hi = ((at[axis] + 1) as f32 * side as f32 + COARSE_GUARD) / size;
            let safe = if step[axis].abs() < 1e-20 { 1e-20 } else { step[axis] };
            let edge = if safe > 0.0 { hi } else { lo };
            until = until.min((edge - start[axis]) / safe);
        }
        let index = ((view[1] * desc.grid + view[0]) * cells[1] + at[1]) * cells[0] + at[0];
        let cell = get(&self.words, base as usize, index as usize);
        let (lo, hi) = (u32::from(cell & 0xff), u32::from(cell >> 8));
        let end = start.z + step.z * until.min(t1);
        let least = lo as f32 / 255.0 * 2.0 - 1.0;
        let greatest = hi as f32 / 255.0 * 2.0 - 1.0;
        let free = hi < lo
            || s.z.min(end) > greatest + COARSE_DEPTH_SLACK
            || s.z.max(end) < least - shell - COARSE_DEPTH_SLACK;
        Skip { until, free }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ViewMapping;

    fn desc(frame: [u32; 2], mips: u32) -> ImpostorDesc {
        ImpostorDesc {
            mapping: ViewMapping::Hemisphere,
            grid: 2,
            frame,
            square: frame[0].max(frame[1]),
            mips,
            center: Vec3::ZERO,
            radius: 1.0,
            bounds_min: Vec3::splat(-1.0),
            bounds_max: Vec3::splat(1.0),
        }
    }

    /// View (1, 0) holds one covered texel at (`x`, `y`) of depth 200 among
    /// uncovered texels of depth 10; the other views hold nothing.
    fn one_texel(desc: &ImpostorDesc, x: u32, y: u32) -> CoarseDepth {
        CoarseDepth::build(desc, desc.mips, |level, cell, out| {
            let (fw, fh) = (desc.frame[0] >> level, desc.frame[1] >> level);
            out.extend((0..fw * fh).map(|i| {
                let here = cell == [1, 0] && level == 0 && (i % fw, i / fw) == (x, y);
                DepthTexel::new(if here { 200 } else { 10 }, if here { 201 } else { 10 }, if here { 255 } else { 0 })
            }));
        })
    }

    fn cell_of(coarse: &CoarseDepth, desc: &ImpostorDesc, level: u32, view: u32, top: bool, cx: u32, cy: u32) -> u16 {
        let (fine, top_base) = coarse.grids(level).unwrap();
        let side = if top { COARSE_CELL * COARSE_TOP } else { COARSE_CELL };
        let cells = cells(desc, level, side);
        let base = if top { top_base } else { fine };
        get(&coarse.words, base as usize, ((view * cells[1] + cy) * cells[0] + cx) as usize)
    }

    #[test]
    fn a_cell_holds_every_texel_a_sample_within_its_reach_can_read() {
        let d = desc([32, 20], 2);
        // Texel (8, 7): the first of cell (1, 0), read from cell (0, 0) too by samples past x = 7.5.
        let coarse = one_texel(&d, 8, 7);
        // The pair at (7, 6..7) and (8, ..) blends the uncovered 10s with it.
        assert_eq!(cell_of(&coarse, &d, 0, 1, false, 0, 0), 10 | 201 << 8);
        assert_eq!(cell_of(&coarse, &d, 0, 1, false, 1, 0), 10 | 201 << 8);
        // Row 7 is read from cell row 1 by samples below y = 8.5 (the pair at y = 7).
        assert_eq!(cell_of(&coarse, &d, 0, 1, false, 1, 1), 10 | 201 << 8);
        // Two cells on, nothing of it; the other views and the level without cover: empty.
        assert_eq!(cell_of(&coarse, &d, 0, 1, false, 3, 0), EMPTY);
        assert_eq!(cell_of(&coarse, &d, 0, 1, false, 1, 2), EMPTY);
        assert_eq!(cell_of(&coarse, &d, 0, 0, false, 1, 0), EMPTY);
        assert_eq!(cell_of(&coarse, &d, 1, 1, false, 0, 0), EMPTY);
        // The top cell is the union of its cells.
        assert_eq!(cell_of(&coarse, &d, 0, 1, true, 0, 0), 10 | 201 << 8);
        assert_eq!(cell_of(&coarse, &d, 0, 3, true, 0, 0), EMPTY);
    }

    #[test]
    fn a_ray_past_a_cell_s_depths_is_free_and_one_through_them_is_not() {
        let d = desc([32, 32], 1);
        let coarse = one_texel(&d, 12, 12);
        let (fine, top) = coarse.grids(0).unwrap();
        // Along the view's axis through the texel's cell: depths 200..201 of 255 are 0.569..0.577.
        let at = Vec3::new(12.5 / 32.0, 12.5 / 32.0, 0.0);
        let along = |from: f32, to: f32, base: u32, side: u32| {
            coarse.test(&d, 0, [1, 0], base, side, at + Vec3::Z * from, Vec3::Z * (to - from), 0.0, 1.0, 0.12)
        };
        // In front of the surface and its slack, never reaching it.
        assert!(along(1.0, 0.59, fine, COARSE_CELL).free);
        // Reaching the surface, or inside the shell behind it (the uncovered 10s are blended in: down to -0.92).
        assert!(!along(1.0, 0.5, fine, COARSE_CELL).free);
        assert!(!along(0.2, 0.1, fine, COARSE_CELL).free);
        assert!(!along(1.0, 0.5, top, COARSE_CELL * COARSE_TOP).free);
        // Behind everything the cell can read, shell included.
        assert!(along(-1.05, -1.2, fine, COARSE_CELL).free);
        // A ray that does not move across the view never leaves its cell.
        assert!(along(1.0, 0.59, fine, COARSE_CELL).until > 1e10);
        // Another view's cell there is empty whatever the depths.
        let other = coarse.test(&d, 0, [0, 0], fine, COARSE_CELL, at, Vec3::Z, 0.0, 1.0, 0.12);
        assert!(other.free);
    }

    #[test]
    fn a_ray_leaves_a_cell_a_guard_past_its_edge() {
        let d = desc([32, 32], 1);
        let coarse = one_texel(&d, 12, 12);
        let (fine, _) = coarse.grids(0).unwrap();
        // From x = 9 texels moving +x a texel a unit of t: cell 1 ends at 16, the guard at 16.25.
        let start = Vec3::new(9.0 / 32.0, 0.5, 0.9);
        let skip = coarse.test(&d, 0, [1, 0], fine, COARSE_CELL, start, Vec3::new(1.0 / 32.0, 0.0, 0.0), 0.0, 100.0, 0.12);
        assert!((skip.until - 7.25).abs() < 1e-3, "{}", skip.until);
        // Moving -x: the guard at 7.75.
        let skip = coarse.test(&d, 0, [1, 0], fine, COARSE_CELL, start, Vec3::new(-1.0 / 32.0, 0.0, 0.0), 0.0, 100.0, 0.12);
        assert!((skip.until - 1.25).abs() < 1e-3, "{}", skip.until);
    }

    #[test]
    fn stored_words_round_trip_and_a_wrong_size_or_offset_is_refused() {
        let d = desc([32, 20], 2);
        let coarse = one_texel(&d, 8, 7);
        // Level 0: 4 x 3 fine cells and 1 top cell a view, four views; level 1: 2 x 2 and 1.
        assert_eq!(coarse.words.len(), 4 + 24 + 2 + 8 + 2);
        assert_eq!(CoarseDepth::from_words(&d, coarse.cell, coarse.words.clone()), Ok(coarse.clone()));
        let mut short = coarse.words.clone();
        short.pop();
        assert!(CoarseDepth::from_words(&d, coarse.cell, short).is_err());
        let mut moved = coarse.words.clone();
        moved[1] += 1;
        assert!(CoarseDepth::from_words(&d, coarse.cell, moved).is_err());
        assert!(CoarseDepth::from_words(&d, 4, coarse.words.clone()).is_err(), "another cell size is another layout");
        assert!(CoarseDepth::from_words(&d, 0, coarse.words.clone()).is_err());
        assert!(CoarseDepth::from_words(&d, coarse.cell, vec![0; 3]).is_err());
        // Fewer levels than the atlas has: the rest have no grid.
        let first = CoarseDepth::build(&d, 1, |_, _, out| out.extend([DepthTexel::default(); 32 * 20]));
        assert_eq!(first.grids(1), None);
        assert_eq!(CoarseDepth::from_words(&d, first.cell, first.words.clone()), Ok(first));
    }
}
