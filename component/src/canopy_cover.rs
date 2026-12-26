//! The canopy cover grid for the sun past its traced range (`helio_mesh_api::RAY_CANOPY_COVER`): the
//! coarse volumes (`CanopyVolumes`) of a wide area splatted top-down onto a grid of square cells, each
//! holding where its canopy starts and ends and how much of the cell it covers. The sun pass dims the
//! sun by the cover where a surface lies under the canopy (`shadows.sun_far_cover`), so far forest floor
//! stays shaded without a ray: the web reference's far-field stand-in (sun 1 - 0.8 x cover on the ground),
//! here with the depth into the canopy since one G-buffer holds our ground and our crowns.
//!
//! Each cell also sums the volumes' crowns (`CanopyVolume::crowns`, by the share of the cell each covers):
//! the crown cover index the canopy's sky occlusion of what lies beneath reads
//! (`helio_pass_mesh_rays::canopy_sky`), times the project's `ray_tracing.canopy_sky_occlusion`.

use glam::DVec3;
use helio_mesh_api::CanopyVolume;

/// Cells on a side.
pub(crate) const SIDE: usize = 256;
/// Most cells a volume's footprint spans on an axis (a volume wider than this is not splatted whole).
const MAX_SPAN: usize = 64;

/// One cell: canopy bottom and top (world metres, bottom > top while empty), cover (0..=1) and crowns
/// (the crown cover index, uncapped).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cell {
    bottom: f32,
    top: f32,
    cover: f32,
    crowns: f32,
}

const EMPTY: Cell = Cell {
    bottom: f32::INFINITY,
    top: f32::NEG_INFINITY,
    cover: 0.0,
    crowns: 0.0,
};

/// The grid, in world metres: cell (0, 0) starts at `anchor` (x, z).
pub(crate) struct CoverGrid {
    cells: Vec<Cell>,
    anchor: [f64; 2],
    cell: f32,
}

impl CoverGrid {
    /// The cover of `volumes` over the square of half-size `radius` about `eye`. The anchor snaps to the
    /// cell size so a grid built from a nearby eye lines up with the last.
    pub(crate) fn build(eye: DVec3, radius: f32, volumes: &[CanopyVolume]) -> Self {
        let cell = (2.0 * radius / SIDE as f32).max(1.0);
        let snap = |v: f64| ((v - f64::from(radius)) / f64::from(cell)).floor() * f64::from(cell);
        let mut grid = Self {
            cells: vec![EMPTY; SIDE * SIDE],
            anchor: [snap(eye.x), snap(eye.z)],
            cell,
        };
        for volume in volumes.iter().filter(|v| v.density > 0.0) {
            grid.splat(volume);
        }
        grid
    }

    /// Overlap of `[lo, hi]` with cell `i` (of the axis starting at `anchor`), as a share of the cell.
    fn share(&self, anchor: f64, i: usize, lo: f64, hi: f64) -> f32 {
        let start = anchor + i as f64 * f64::from(self.cell);
        let end = start + f64::from(self.cell);
        ((hi.min(end) - lo.max(start)) / f64::from(self.cell)).clamp(0.0, 1.0) as f32
    }

    fn splat(&mut self, v: &CanopyVolume) {
        let cell = f64::from(self.cell);
        let range = |axis: usize| {
            let (lo, hi) = (
                v.center[axis] - f64::from(v.half_extents[axis]),
                v.center[axis] + f64::from(v.half_extents[axis]),
            );
            let anchor = self.anchor[axis / 2];
            let first = ((lo - anchor) / cell).floor().max(0.0);
            let last = ((hi - anchor) / cell).floor().min(SIDE as f64 - 1.0);
            (lo, hi, first as usize, last as i64)
        };
        let (xlo, xhi, x0, x1) = range(0);
        let (zlo, zhi, z0, z1) = range(2);
        if x1 < x0 as i64 || z1 < z0 as i64 {
            return;
        }
        let (x1, z1) = (
            (x1 as usize).min(x0 + MAX_SPAN),
            (z1 as usize).min(z0 + MAX_SPAN),
        );
        let (bottom, top) = (
            (v.center[1] - f64::from(v.half_extents[1])) as f32,
            (v.center[1] + f64::from(v.half_extents[1])) as f32,
        );
        for z in z0..=z1 {
            let sz = self.share(self.anchor[1], z, zlo, zhi);
            for x in x0..=x1 {
                let share = self.share(self.anchor[0], x, xlo, xhi) * sz;
                let covered = (v.density.clamp(0.0, 1.0) * share).min(1.0);
                if covered <= 0.0 {
                    continue;
                }
                let at = &mut self.cells[z * SIDE + x];
                at.cover = 1.0 - (1.0 - at.cover) * (1.0 - covered);
                at.crowns += v.crowns.max(0.0) * share;
                at.bottom = at.bottom.min(bottom);
                at.top = at.top.max(top);
            }
        }
    }

    /// Whether any cell has canopy.
    pub(crate) fn is_empty(&self) -> bool {
        self.cells.iter().all(|c| c.cover <= 0.0)
    }

    /// The buffer's contents (`RAY_CANOPY_COVER`) for a frame whose origin is `origin`: the header
    /// (anchor x, anchor z, cell, side) then the cells (bottom, top, cover, crowns times `sky`), all
    /// frame-relative.
    pub(crate) fn words(&self, origin: DVec3, sky: f32) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity(1 + self.cells.len());
        out.push([
            (self.anchor[0] - origin.x) as f32,
            (self.anchor[1] - origin.z) as f32,
            self.cell,
            SIDE as f32,
        ]);
        out.extend(self.cells.iter().map(|c| {
            if c.cover > 0.0 {
                [
                    (f64::from(c.bottom) - origin.y) as f32,
                    (f64::from(c.top) - origin.y) as f32,
                    c.cover,
                    c.crowns * sky.max(0.0),
                ]
            } else {
                [0.0; 4]
            }
        }));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(center: [f64; 3], half: [f32; 3], density: f32) -> CanopyVolume {
        CanopyVolume {
            center,
            half_extents: half,
            density,
            crowns: 2.0 * density,
        }
    }

    #[test]
    fn a_volume_covers_the_cells_under_it_by_its_density() {
        let eye = DVec3::ZERO;
        let grid = CoverGrid::build(
            eye,
            1024.0,
            &[volume([100.5, 20.0, 100.5], [16.0, 8.0, 16.0], 0.5)],
        );
        let words = grid.words(DVec3::ZERO, 1.0);
        assert_eq!(words.len(), 1 + SIDE * SIDE);
        assert_eq!(words[0][2], 8.0);
        assert_eq!(words[0][3], SIDE as f32);
        // The cell holding the volume's centre (cell 8 m).
        let cx = ((100.5 - grid.anchor[0]) / 8.0) as usize;
        let cz = ((100.5 - grid.anchor[1]) / 8.0) as usize;
        let c = words[1 + cz * SIDE + cx];
        assert!(
            (c[2] - 0.5).abs() < 1e-6,
            "inside a cell wholly under it: {c:?}"
        );
        assert_eq!((c[0], c[1]), (12.0, 28.0));
        assert_eq!(words[1], [0.0; 4], "a far corner is empty");
    }

    #[test]
    fn overlapping_volumes_combine_as_independent_cover() {
        let v = volume([4.0, 10.0, 4.0], [4.0, 5.0, 4.0], 0.5);
        let grid = CoverGrid::build(DVec3::ZERO, 1024.0, &[v, v]);
        let words = grid.words(DVec3::ZERO, 1.0);
        let best = words[1..].iter().map(|c| c[2]).fold(0.0f32, f32::max);
        assert!((best - 0.75).abs() < 1e-5, "{best}");
    }

    #[test]
    fn crowns_add_up_by_share_and_take_the_sky_scale() {
        // Two volumes over one 8 m cell, one of them over half of it.
        let whole = volume([4.0, 10.0, 4.0], [4.0, 5.0, 4.0], 0.5);
        let half = volume([2.0, 10.0, 4.0], [2.0, 5.0, 4.0], 1.0);
        let grid = CoverGrid::build(DVec3::ZERO, 1024.0, &[whole, half]);
        let cell = |sky: f32| {
            grid.words(DVec3::ZERO, sky)
                .into_iter()
                .skip(1)
                .find(|c| c[2] > 0.0)
                .unwrap()
        };
        assert!(
            (cell(1.0)[3] - (1.0 + 2.0 * 0.5)).abs() < 1e-5,
            "{:?}",
            cell(1.0)
        );
        assert!((cell(0.5)[3] - 1.0).abs() < 1e-5);
        assert_eq!(cell(0.0)[3], 0.0, "0 turns the sky occlusion off");
        assert_eq!(
            cell(0.0)[2],
            cell(1.0)[2],
            "the cover is the sun's, untouched"
        );
    }

    /// The canopy's sky occlusion, the grid's reader, validates with the snippets its pass builds it with.
    #[test]
    fn the_canopy_sky_shader_validates() {
        let source = helio_core::shader::resolve_with(
            helio_pass_mesh_rays::canopy_sky::SOURCE,
            &helio_pass_mesh_rays::canopy_sky::SNIPPETS,
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn a_volume_outside_the_square_or_without_density_adds_nothing() {
        let grid = CoverGrid::build(
            DVec3::ZERO,
            1024.0,
            &[
                volume([50_000.0, 0.0, 0.0], [10.0; 3], 1.0),
                volume([0.0, 0.0, 0.0], [10.0; 3], 0.0),
            ],
        );
        assert!(grid.is_empty());
    }

    #[test]
    fn the_cells_are_frame_relative() {
        let grid = CoverGrid::build(
            DVec3::ZERO,
            1024.0,
            &[volume([4.0, 110.0, 4.0], [4.0, 5.0, 4.0], 1.0)],
        );
        let origin = DVec3::new(1000.0, 100.0, -1000.0);
        let words = grid.words(origin, 1.0);
        let cell = words.iter().skip(1).find(|c| c[2] > 0.0).unwrap();
        assert_eq!((cell[0], cell[1]), (5.0, 15.0));
        assert_eq!(words[0][0], (grid.anchor[0] - 1000.0) as f32);
    }
}
