//! Which levels the cook keeps: acceptance by rendered coverage (`docs/public/docs/engine-dev/geometry/clade.md`,
//! cook stage 6, "L1 ... accept the lowest triangle count whose coverage IoU clears a bound").
//!
//! A level's geometric error says how far its surface moved, not what it covers: a simplified
//! leaf grown back to its area, a needle widened across its axis or a tube widened along its
//! normals can each stay within half a pixel everywhere and still cover a few percent more or
//! less than the piece did, and a plant of 10^5 such pieces shows that bias as a whole.
//!
//! So each level is drawn as it will be drawn (its growth or widening applied) and compared with
//! L0 from 26 directions (the cube's faces, edges and corners), orthographic, at the pixel size
//! where the level is first chosen (its error over the cook's pixel error: the closest it is
//! ever seen). Coverage is point-sampled on a fine grid whose cell is tied to the piece's
//! thinnest part (a quarter of it), so a needle or twig a fraction of a pixel wide is measured,
//! then box-filtered to the pixel grid (fractional coverage, as the resolved picture has).
//!
//! A level is kept when its soft IoU against L0, summed over the directions (each weighing by
//! what it covers), is no lower than L0's own against L0 moved by a quarter of a pixel: the
//! fidelity gate's floor rule, per piece. A level that fails is dropped from the chain; the
//! choice then keeps a finer one at that distance.
//!
//! Bounds on the covered area were measured and rejected (`docs/public/docs/engine-dev/geometry/clade.md`, "As
//! built", M8): per piece, the area a level covers does not predict the plant's. A bound of
//! 0.5 to 1.5% on the sum, or 5 to 15% in the worst single direction, refuses the scanned beech's
//! coarse leaf levels (its hand-over cost 348 k -> 1.3 to 3.1 M triangles) though the plant passes
//! with them; setting each level's growth to restore its summed coverage moved the generated
//! plants' area the wrong way (pine -3%). What the plant's area follows is how its pieces face the
//! camera, which a piece alone does not know.

use crate::fidelity::V3;

/// The bound a level is accepted under.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Acceptance {
    /// The pixel error levels are chosen under (the level is measured at the pixel size where
    /// its error projects to this).
    pub pixel_error: f32,
    /// The soft IoU may fall below the quarter-pixel floor by this much (0: the floor itself).
    pub iou_slack: f64,
    /// A foliage level needing more than this growth to restore L0's area is refused (its outline
    /// has lost too much of the piece: a lobed leaf as one triangle grown 1.8x). 0: no bound.
    pub max_grow: f32,
}

impl Acceptance {
    /// Quality first: the gate's floor rule itself.
    pub const DEFAULT: Self = Self {
        pixel_error: crate::cook::DEFAULT_PIXEL_ERROR,
        iou_slack: 0.0,
        max_grow: 0.0,
    };
}

/// Largest pixel grid across the piece the measure uses (a level first chosen with the piece
/// larger than this on screen is measured at this size: its error is under 1/512 of the piece).
const MAX_PIXELS: f32 = 256.0;
/// Largest number of fine samples in one direction's raster (a piece much thinner than its
/// pixels, seen so that its bounds are square, is sampled no finer than this).
const MAX_SAMPLES: f32 = 4.0 * 1024.0 * 1024.0;

/// The 26 directions: cube faces, edges and corners.
pub fn directions() -> Vec<V3> {
    let mut d = Vec::with_capacity(26);
    for x in -1i32..=1 {
        for y in -1i32..=1 {
            for z in -1i32..=1 {
                if (x, y, z) != (0, 0, 0) {
                    let l = ((x * x + y * y + z * z) as f32).sqrt();
                    d.push([x as f32 / l, y as f32 / l, z as f32 / l]);
                }
            }
        }
    }
    d
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: V3) -> V3 {
    let l = dot(a, a).sqrt().max(1e-30);
    a.map(|x| x / l)
}

/// An orthographic image basis (u, v) for looking along `d`.
pub(crate) fn basis(d: V3) -> (V3, V3) {
    let up = if d[1].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = norm(cross(up, d));
    (u, cross(d, u))
}

/// Fractional coverage of triangles projected on (u, v): a grid of `nx x ny` pixels of `px`
/// units from (`u0`, `v0`), each sampled at `k x k` points, offset by (`du`, `dv`) units.
#[expect(clippy::too_many_arguments)] // one raster's frame: origin, grid, samples, offset
fn coverage(
    tris: &[[[f32; 2]; 3]],
    u0: f32,
    v0: f32,
    px: f32,
    nx: usize,
    ny: usize,
    k: usize,
    du: f32,
    dv: f32,
) -> Vec<f32> {
    let (fx, fy) = (nx * k, ny * k);
    let cell = px / k as f32;
    let mut hit = vec![false; fx * fy];
    for t in tris {
        // Sample (i + 0.5) * cell + u0 + du: sample space s = (u - u0 - du) / cell - 0.5.
        let p: [[f32; 2]; 3] =
            t.map(|q| [(q[0] - u0 - du) / cell - 0.5, (q[1] - v0 - dv) / cell - 0.5]);
        let area =
            (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
        if area == 0.0 {
            continue;
        }
        let s = area.signum();
        let x0 = p
            .iter()
            .map(|q| q[0])
            .fold(f32::MAX, f32::min)
            .ceil()
            .max(0.0) as usize;
        let x1 = p
            .iter()
            .map(|q| q[0])
            .fold(f32::MIN, f32::max)
            .floor()
            .min(fx as f32 - 1.0);
        let y0 = p
            .iter()
            .map(|q| q[1])
            .fold(f32::MAX, f32::min)
            .ceil()
            .max(0.0) as usize;
        let y1 = p
            .iter()
            .map(|q| q[1])
            .fold(f32::MIN, f32::max)
            .floor()
            .min(fy as f32 - 1.0);
        if x1 < 0.0 || y1 < 0.0 {
            continue;
        }
        let (x1, y1) = (x1 as usize, y1 as usize);
        let edge = |a: [f32; 2], b: [f32; 2], x: f32, y: f32| {
            s * ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]))
        };
        for y in y0..=y1 {
            let row = y * fx;
            for x in x0..=x1 {
                let (xf, yf) = (x as f32, y as f32);
                if edge(p[0], p[1], xf, yf) >= 0.0
                    && edge(p[1], p[2], xf, yf) >= 0.0
                    && edge(p[2], p[0], xf, yf) >= 0.0
                {
                    hit[row + x] = true;
                }
            }
        }
    }
    let inv = 1.0 / (k * k) as f32;
    let mut out = vec![0f32; nx * ny];
    for y in 0..fy {
        for x in 0..fx {
            if hit[y * fx + x] {
                out[(y / k) * nx + x / k] += inv;
            }
        }
    }
    out
}

/// Soft intersection, union and the two covered areas.
fn soft(a: &[f32], b: &[f32]) -> (f64, f64, f64, f64) {
    let (mut i, mut u, mut sa, mut sb) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        i += x.min(y) as f64;
        u += x.max(y) as f64;
        sa += x as f64;
        sb += y as f64;
    }
    (i, u, sa, sb)
}

/// How a level covers against L0, summed over the 26 directions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Coverage {
    /// Soft IoU of the level against L0.
    pub iou: f64,
    /// Soft IoU of L0 against itself moved by a quarter of a pixel (the floor).
    pub floor: f64,
    /// The level's covered area over L0's.
    pub area: f64,
}

impl Coverage {
    pub fn accepted(&self, a: &Acceptance) -> bool {
        self.iou >= self.floor - a.iou_slack
    }

    /// Whether the covered area is within `max_change` of L0's (0.03: 3% either way). Not part of
    /// [`Self::accepted`]: per piece the bound was measured and rejected (module doc). A level
    /// merged across pieces is held to it (`crate::coarse`): it is drawn without the per-piece
    /// enlargement that restores a thinned piece's area, and at its large pixel size the IoU floor
    /// alone let a level through that had lost a quarter of its area.
    pub fn area_within(&self, max_change: f64) -> bool {
        (self.area - 1.0).abs() <= max_change
    }
}

/// `level` (its triangles over its drawn positions) against `l0` (L0's triangles over the
/// piece's positions) at pixel size `px`, with fine cells no larger than `thin / 4`.
pub fn measure(
    l0_pos: &[V3],
    l0: &[[u32; 3]],
    pos: &[V3],
    level: &[[u32; 3]],
    px: f32,
    thin: f32,
) -> Coverage {
    // Sums over the directions (each direction weighs by what it covers: an edge-on leaf
    // covers nothing and says nothing).
    let (mut inter, mut union, mut f_inter, mut f_union, mut s_l, mut s_0) =
        (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for d in directions() {
        let (u, v) = basis(d);
        let proj = |ps: &[V3], tris: &[[u32; 3]]| -> Vec<[[f32; 2]; 3]> {
            tris.iter()
                .map(|t| t.map(|i| [dot(ps[i as usize], u), dot(ps[i as usize], v)]))
                .collect()
        };
        let (a, b) = (proj(l0_pos, l0), proj(pos, level));
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for q in a.iter().chain(&b).flatten() {
            for c in 0..2 {
                lo[c] = lo[c].min(q[c]);
                hi[c] = hi[c].max(q[c]);
            }
        }
        let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-9);
        let px = px.max(extent / MAX_PIXELS);
        // Bounds fall mid-pixel: a piece whose edge lies on the bounds (any axis-aligned piece)
        // then does not sit on a pixel edge, where a quarter-pixel move would carry it whole into
        // the next pixel and make the floor depend on the grid's phase.
        let (u0, v0) = (lo[0] - 1.5 * px, lo[1] - 1.5 * px);
        let nx = ((hi[0] - lo[0]) / px).ceil() as usize + 4;
        let ny = ((hi[1] - lo[1]) / px).ceil() as usize + 4;
        let k = (4.0 * px / thin.max(1e-9)).ceil().clamp(
            1.0,
            (MAX_SAMPLES / (nx * ny) as f32).sqrt().floor().max(1.0),
        ) as usize;
        let c0 = coverage(&a, u0, v0, px, nx, ny, k, 0.0, 0.0);
        let cl = coverage(&b, u0, v0, px, nx, ny, k, 0.0, 0.0);
        let moved = coverage(&a, u0, v0, px, nx, ny, k, 0.25 * px, 0.25 * px);
        // In area units (a direction whose bounds exceed the pixel grid has larger pixels).
        let cell = (px as f64) * (px as f64);
        let (i, u, sl, s0) = soft(&cl, &c0);
        let (fi, fu, _, _) = soft(&moved, &c0);
        (inter, union, f_inter, f_union, s_l, s_0) = (
            inter + i * cell,
            union + u * cell,
            f_inter + fi * cell,
            f_union + fu * cell,
            s_l + sl * cell,
            s_0 + s0 * cell,
        );
    }
    Coverage {
        iou: inter / union.max(1e-12),
        floor: f_inter / f_union.max(1e-12),
        area: s_l / s_0.max(1e-12),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(s: f32) -> (Vec<V3>, Vec<[u32; 3]>) {
        (
            vec![[0.0, 0.0, 0.0], [s, 0.0, 0.0], [s, s, 0.0], [0.0, s, 0.0]],
            vec![[0, 1, 2], [0, 2, 3]],
        )
    }

    /// The same geometry covers the same; the floor is below 1 and above what a much larger
    /// copy gets; area follows the size.
    #[test]
    fn coverage_tracks_area() {
        let (p, t) = square(1.0);
        let same = measure(&p, &t, &p, &t, 0.05, 1.0);
        assert!(
            (same.iou - 1.0).abs() < 1e-9 && (same.area - 1.0).abs() < 1e-9,
            "{same:?}"
        );
        assert!(same.floor < 1.0 && same.floor > 0.8, "{same:?}");
        assert!(same.accepted(&Acceptance::DEFAULT));
        let big: Vec<V3> = p.iter().map(|q| q.map(|x| x * 1.1)).collect();
        let grown = measure(&p, &t, &big, &t, 0.05, 1.0);
        assert!(grown.area > 1.15 && grown.area < 1.27, "{grown:?}");
        assert!(!grown.accepted(&Acceptance::DEFAULT));
        assert!(same.area_within(0.03) && !grown.area_within(0.03) && grown.area_within(0.3));
    }

    /// A needle much thinner than the pixel is measured by its fine cells, not missed.
    #[test]
    fn thin_pieces_are_measured() {
        let w = 0.001;
        let p = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, w, 0.0],
            [0.0, w, 0.0],
        ];
        let t = vec![[0, 1, 2], [0, 2, 3]];
        let wide: Vec<V3> = p.iter().map(|q| [q[0], q[1] * 1.5, q[2]]).collect();
        let c = measure(&p, &t, &wide, &t, 0.05, w);
        // A 1 mm needle at 5 cm pixels, widened by half: measured as half again its area.
        assert!(c.area > 1.4 && c.area < 1.6, "{c:?}");
        assert!(!c.accepted(&Acceptance::DEFAULT), "{c:?}");
    }
}
