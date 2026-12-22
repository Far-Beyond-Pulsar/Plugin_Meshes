//! Cells and triangles in one picture, by the camera, light and samples of [`crate::fidelity`].
//!
//! A ray through a cell is stopped with the chance `1 - exp(-depth)`. [`Scene::averaged`] takes that
//! chance as a share: along each ray the cells before the nearest triangle are laid over each other,
//! front to back. There is no chance in it. [`Scene::sampled`] is one frame as a renderer without
//! blending draws it: one ray a pixel, each cell there or not by a hash of the cell, the pixel and
//! the frame, the nearest one shown with one normal of its surface. Averaged over frames it becomes
//! the first picture.
//!
//! A placement of cells is a rotation (or a mirroring) and one scale.

use rayon::prelude::*;

use crate::fidelity::{linear_to_srgb, r2, raster, sample_hash, Camera, Image, Light, Plant, V3};
use crate::skeleton::{apply, cross, dot, mean_scale, sub, unit};

use super::look::Look;
use super::Voxels;

/// Rows of samples one thread works through at a time.
const BAND: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct Placed<'a> {
    pub cells: &'a Voxels,
    pub m: [[f32; 4]; 3],
}

#[derive(Clone, Debug)]
pub struct Scene<'a> {
    pub triangles: &'a Plant,
    /// Cells with their looks ([`Voxels::seen`]).
    pub cells: Vec<Placed<'a>>,
}

#[derive(Clone, Copy, Debug)]
pub struct View {
    pub cam: Camera,
    pub w: u32,
    pub h: u32,
    pub light: Light,
}

/// A picture in linear light over black.
#[derive(Clone, Debug)]
pub struct Linear {
    pub w: u32,
    pub h: u32,
    pub coverage: Vec<f32>,
    pub rgb: Vec<V3>,
}

impl Linear {
    /// The frames averaged, as a temporal pass does: in linear light.
    pub fn mean(frames: &[Linear]) -> Linear {
        let share = 1.0 / frames.len().max(1) as f32;
        let mut out = Linear { coverage: vec![0.0; frames[0].coverage.len()], rgb: vec![[0.0; 3]; frames[0].rgb.len()], ..frames[0] };
        for f in frames {
            out.coverage.iter_mut().zip(&f.coverage).for_each(|(o, c)| *o += c * share);
            out.rgb.iter_mut().zip(&f.rgb).for_each(|(o, c)| *o = std::array::from_fn(|k| o[k] + c[k] * share));
        }
        out
    }

    pub fn image(&self) -> Image {
        Image { w: self.w, h: self.h, coverage: self.coverage.clone(), rgb: self.rgb.iter().map(|c| c.map(|x| linear_to_srgb(x) * 255.0)).collect() }
    }
}

/// The camera as [`raster`] projects by it.
struct Eye {
    at: V3,
    axes: [V3; 3],
    /// Samples a unit, at a depth of one.
    scale: f32,
    middle: [f32; 2],
    size: [usize; 2],
}

impl Eye {
    fn of(view: &View, ss: u32, jitter: [f32; 2]) -> Self {
        let f = view.cam.forward();
        let right = unit(cross(f, [0.0, 1.0, 0.0])).unwrap_or([1.0, 0.0, 0.0]);
        let size = [view.w * ss, view.h * ss];
        let middle = std::array::from_fn(|k| size[k] as f32 * 0.5 + jitter[k] * ss as f32);
        Self { at: view.cam.eye, axes: [right, cross(right, f), f], scale: view.cam.scale(size[1]), middle, size: size.map(|s| s as usize) }
    }

    /// Across, down, and the depth.
    fn on_screen(&self, p: V3) -> V3 {
        let [x, y, z] = self.axes.map(|a| dot(sub(p, self.at), a));
        [self.middle[0] + x / z * self.scale, self.middle[1] - y / z * self.scale, z]
    }

    /// The samples between `from` and `to` along one side of the picture.
    fn span(&self, k: usize, from: f32, to: f32) -> [u32; 2] {
        [(from - 0.5).ceil().max(0.0) as u32, ((to - 0.5).floor() + 1.0).clamp(0.0, self.size[k] as f32) as u32]
    }
}

/// One placement of cells: the camera's axes and the light in its own space.
struct Frame<'a> {
    placed: &'a Placed<'a>,
    scale: f32,
    axes: [V3; 3],
    light: Light,
}

/// A cell on the picture.
struct Seen {
    frame: u32,
    cell: u32,
    at: V3,
    x: [u32; 2],
    y: [u32; 2],
    /// A ray's course through the cells' space over one unit of depth.
    along: V3,
    /// Toward the viewer, unit length.
    toward: V3,
}

/// A ray in a cell.
struct Hit {
    sample: u32,
    seen: u32,
    from: f32,
    to: f32,
    depth: f32,
}

impl<'a> Frame<'a> {
    fn of(placed: &'a Placed<'a>, eye: &Eye, light: &Light) -> Self {
        let scale = mean_scale(&placed.m);
        let own = |v: V3| -> V3 { std::array::from_fn(|k| (0..3).map(|r| placed.m[r][k] * v[r]).sum::<f32>() / (scale * scale)) };
        Self { placed, scale, axes: eye.axes.map(own), light: Light { to_light: own(light.to_light).map(|x| x * scale), ..*light } }
    }

    fn seen(&self, frame: u32, cell: u32, eye: &Eye) -> Option<Seen> {
        let v = self.placed.cells;
        let c = v.cells[cell as usize].at;
        let at = eye.on_screen(apply(&self.placed.m, std::array::from_fn(|k| v.origin[k] + (c[k] as f32 + 0.5) * v.cell)));
        if at[2] <= 2.0 * v.cell * self.scale {
            return None;
        }
        let reach = |a: V3| 0.5 * v.cell * self.scale * self.scale * a.iter().map(|x| x.abs()).sum::<f32>() * eye.scale / at[2];
        // The rays spread within a cell: a little more than its outline.
        let [rx, ry] = [self.axes[0], self.axes[1]].map(|a| 1.05 * reach(a));
        let (x, y) = (eye.span(0, at[0] - rx, at[0] + rx), eye.span(1, at[1] - ry, at[1] + ry));
        if x[0] >= x[1] || y[0] >= y[1] {
            return None;
        }
        let (across, up) = ((at[0] - eye.middle[0]) / eye.scale, (eye.middle[1] - at[1]) / eye.scale);
        let along: V3 = std::array::from_fn(|k| self.axes[2][k] + across * self.axes[0][k] + up * self.axes[1][k]);
        Some(Seen { frame, cell, at, x, y, along, toward: unit(along.map(|x| -x))? })
    }

    /// Where the ray through the sample (`x`, `y`) is in the cell, as depths, and what it meets there.
    fn hit(&self, s: &Seen, eye: &Eye, x: u32, y: u32) -> Option<[f32; 3]> {
        let v = self.placed.cells;
        let step = s.at[2] / eye.scale;
        let (dx, dy) = ((x as f32 + 0.5 - s.at[0]) * step, (s.at[1] - y as f32 - 0.5) * step);
        let (mut from, mut to) = (f32::NEG_INFINITY, f32::INFINITY);
        for k in 0..3 {
            let o = dx * self.axes[0][k] + dy * self.axes[1][k];
            if s.along[k].abs() < 1e-9 {
                if o.abs() > 0.5 * v.cell {
                    return None;
                }
                continue;
            }
            let (a, b) = ((-0.5 * v.cell - o) / s.along[k], (0.5 * v.cell - o) / s.along[k]);
            from = from.max(a.min(b));
            to = to.min(a.max(b));
        }
        let depth = v.cells[s.cell as usize].depth;
        let met = (0..3).map(|k| depth[k] * s.along[k].abs()).sum::<f32>() * (to - from) / v.cell;
        (to > from && met > 0.0).then_some([s.at[2] + from, s.at[2] + to, met])
    }
}

impl Scene<'_> {
    /// The picture with `ss` x `ss` samples a pixel, moved by `shift` pixels.
    pub fn averaged(&self, view: &View, ss: u32, shift: [f32; 2]) -> Linear {
        self.trace(view, ss, shift, None)
    }

    /// Frame `frame` of one sample a pixel, its rays jittered as the harness jitters them.
    pub fn sampled(&self, view: &View, frame: u32) -> Linear {
        self.trace(view, 1, r2(frame), Some(frame))
    }

    fn cells_seen(&self, frames: &[Frame], eye: &Eye) -> Vec<Seen> {
        frames.par_iter().enumerate().flat_map_iter(|(i, f)| (0..f.placed.cells.cells.len() as u32).filter_map(move |c| f.seen(i as u32, c, eye))).collect()
    }

    fn trace(&self, view: &View, ss: u32, shift: [f32; 2], frame: Option<u32>) -> Linear {
        let (depth, colour) = raster(self.triangles, &view.cam, view.w, view.h, ss, &view.light, shift);
        let eye = Eye::of(view, ss, shift);
        let frames: Vec<Frame> = self.cells.iter().map(|p| Frame::of(p, &eye, &view.light)).collect();
        let seen = self.cells_seen(&frames, &eye);
        // Each cell's mean colour; one normal of a sampled frame is chosen where it is shown.
        let look = |s: &Seen| -> &Look { &frames[s.frame as usize].placed.cells.looks[s.cell as usize] };
        let mean: Vec<V3> = match frame {
            Some(_) => Vec::new(),
            None => seen
                .par_iter()
                .map(|s| {
                    let lit = look(s).mean_lit(s.toward, &frames[s.frame as usize].light);
                    look(s).albedo.map(|c| c * lit)
                })
                .collect(),
        };
        let [columns, rows] = eye.size;
        let mut bands: Vec<Vec<u32>> = vec![Vec::new(); rows.div_ceil(BAND)];
        for (i, s) in seen.iter().enumerate() {
            for band in &mut bands[s.y[0] as usize / BAND..=(s.y[1] as usize - 1) / BAND] {
                band.push(i as u32);
            }
        }
        // Per sample: its colour and whether, or how much, it is covered.
        let samples: Vec<[f32; 4]> = bands
            .par_iter()
            .enumerate()
            .flat_map_iter(|(b, mine)| {
                let (top, end) = (b * BAND, ((b + 1) * BAND).min(rows));
                let mut hits: Vec<Hit> = Vec::new();
                for &i in mine {
                    let s = &seen[i as usize];
                    for y in s.y[0].max(top as u32)..s.y[1].min(end as u32) {
                        for x in s.x[0]..s.x[1] {
                            if let Some([from, to, depth]) = frames[s.frame as usize].hit(s, &eye, x, y) {
                                hits.push(Hit { sample: ((y as usize - top) * columns) as u32 + x, seen: i, from, to, depth });
                            }
                        }
                    }
                }
                hits.sort_unstable_by(|a, b| a.sample.cmp(&b.sample).then((a.from + a.to).total_cmp(&(b.from + b.to))).then(a.seen.cmp(&b.seen)));
                let mut out: Vec<[f32; 4]> = Vec::with_capacity((end - top) * columns);
                let mut rest = hits.as_slice();
                for sample in 0..((end - top) * columns) as u32 {
                    let (own, after) = rest.split_at(rest.partition_point(|h| h.sample == sample));
                    rest = after;
                    let at = top * columns + sample as usize;
                    let behind = depth[at].is_finite().then_some(colour[at]);
                    let (mut rgb, mut left) = ([0.0f32; 3], 1.0f32);
                    for h in own {
                        let s = &seen[h.seen as usize];
                        match frame {
                            None => {
                                // Only what lies before the triangle.
                                let before = ((depth[at] - h.from) / (h.to - h.from)).clamp(0.0, 1.0);
                                let stopped = left * (1.0 - (-h.depth * before).exp());
                                rgb = std::array::from_fn(|k| rgb[k] + stopped * mean[h.seen as usize][k]);
                                left -= stopped;
                            }
                            Some(frame) => {
                                if 0.5 * (h.from + h.to) >= depth[at] {
                                    break;
                                }
                                let (x, y) = (at as u32 % columns as u32, at as u32 / columns as u32);
                                let id = s.frame.wrapping_mul(0x9e37_79b1) ^ s.cell.wrapping_mul(0x85eb_ca77) ^ frame.wrapping_mul(0xc2b2_ae3d);
                                let chance = |k: u32| sample_hash(x, y, id.wrapping_add(k));
                                if chance(0) < 1.0 - (-h.depth).exp() {
                                    let lit = Look::lit(look(s).normal_toward(s.toward, [chance(1), chance(2)]), &frames[s.frame as usize].light);
                                    rgb = look(s).albedo.map(|c| c * lit);
                                    left = 0.0;
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(c) = behind {
                        rgb = std::array::from_fn(|k| rgb[k] + left * c[k]);
                        left = 0.0;
                    }
                    out.push([rgb[0], rgb[1], rgb[2], 1.0 - left]);
                }
                out
            })
            .collect();
        let (w, ss) = (view.w as usize, ss as usize);
        let share = 1.0 / (ss * ss) as f32;
        let pixels: Vec<[f32; 4]> = (0..w * view.h as usize)
            .into_par_iter()
            .map(|i| {
                let corner = i / w * ss * columns + i % w * ss;
                (0..ss * ss).map(|k| samples[corner + k / ss * columns + k % ss]).fold([0.0; 4], |a: [f32; 4], s| std::array::from_fn(|k| a[k] + s[k] * share))
            })
            .collect();
        Linear { w: view.w, h: view.h, coverage: pixels.iter().map(|p| p[3]).collect(), rgb: pixels.iter().map(|p| [p[0], p[1], p[2]]).collect() }
    }

    /// Pixels a rasteriser tests at one sample a pixel, over triangles and over cells: the sum of
    /// the boxes around them on the picture.
    pub fn walked(&self, view: &View) -> [u64; 2] {
        let eye = Eye::of(view, 1, [0.0; 2]);
        let area = |x: [u32; 2], y: [u32; 2]| u64::from(x[1].saturating_sub(x[0])) * u64::from(y[1].saturating_sub(y[0]));
        let triangles: u64 = self
            .triangles
            .placements
            .par_iter()
            .map(|pl| {
                let proto = &self.triangles.protos[pl.proto as usize];
                let at: Vec<V3> = proto.verts.iter().map(|v| eye.on_screen(apply(&pl.m, v.p))).collect();
                let side = |t: &[u32; 3], k: usize| {
                    let on = t.map(|i| at[i as usize][k]);
                    eye.span(k, on[0].min(on[1]).min(on[2]), on[0].max(on[1]).max(on[2]))
                };
                proto.tris.iter().map(|t| area(side(t, 0), side(t, 1))).sum::<u64>()
            })
            .sum();
        let frames: Vec<Frame> = self.cells.iter().map(|p| Frame::of(p, &eye, &view.light)).collect();
        [triangles, self.cells_seen(&frames, &eye).iter().map(|s| area(s.x, s.y)).sum()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fidelity::{Material, Placement, Proto, Vertex};

    /// Leaves facing z over half of the square `side` across, at `z`, in alternating strips.
    fn strips(side: f32, z: f32) -> Proto {
        let mut p = Proto::default();
        for i in 0..32 {
            let (x, wide, base) = (side * i as f32 / 32.0, side / 64.0, p.verts.len() as u32);
            for q in [[x, 0.0], [x + wide, 0.0], [x + wide, side], [x, side]] {
                p.verts.push(Vertex { p: [q[0], q[1], z], n: [0.0, 0.0, 1.0], uv: [0.0; 2] });
            }
            p.tris.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
            p.tri_material.extend([0; 2]);
        }
        p
    }

    /// Looks along -z at the unit square's middle, which fills the picture.
    fn view() -> View {
        let cam = Camera { eye: [0.5, 0.5, 50.0], yaw: 0.0, pitch: 0.0, fov_y: 0.0196 };
        View { cam, w: 16, h: 16, light: Light::default() }
    }

    fn mean(l: &Linear) -> [f32; 4] {
        let n = l.coverage.len() as f32;
        let rgb: V3 = std::array::from_fn(|k| l.rgb.iter().map(|c| c[k]).sum::<f32>() / n);
        [rgb[0], rgb[1], rgb[2], l.coverage.iter().sum::<f32>() / n]
    }

    fn close(a: [f32; 4], b: [f32; 4], by: f32) {
        assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < by), "{a:?} {b:?}");
    }

    /// Cells show what the leaves in them show, share and colour, turned and scaled too; and the
    /// frames of one sample average to the same picture.
    #[test]
    fn cells_look_like_what_is_in_them() {
        let leaves = strips(1.0, 0.03);
        let materials = vec![Material { tint: [0.2, 0.5, 0.1], ..Material::default() }];
        let cells = Voxels::seen(&leaves, &materials, &[true], 0.125);
        let nothing = Plant::default();
        // Half the size, turned a quarter about z, about the picture's middle.
        let turned = [[0.0, -0.5, 0.0, 0.75], [0.5, 0.0, 0.0, 0.25], [0.0, 0.0, 0.5, 0.0]];
        for m in [Placement::IDENTITY, turned] {
            let whole = Plant { placements: vec![Placement { proto: 0, m }], ..Plant::single(leaves.clone(), materials.clone()) };
            let truth = mean(&Scene { triangles: &whole, cells: Vec::new() }.averaged(&view(), 8, [0.0; 2]));
            let scene = Scene { triangles: &nothing, cells: vec![Placed { cells: &cells, m }] };
            let averaged = mean(&scene.averaged(&view(), 4, [0.0; 2]));
            close(averaged, truth, 0.03);
            let frames: Vec<Linear> = (0..64).map(|f| scene.sampled(&view(), f)).collect();
            assert!(frames[0].coverage.iter().all(|&c| c == 0.0 || c == 1.0));
            close(mean(&Linear::mean(&frames)), averaged, 0.03);
        }
    }

    /// A triangle before the cells hides them; behind them it shows through.
    #[test]
    fn cells_and_triangles_hide_each_other() {
        let grey = |tint: V3| vec![Material { tint, ..Material::default() }];
        let cells = Voxels::seen(&strips(1.0, 0.03), &grey([0.0, 0.5, 0.0]), &[true], 0.125);
        let sheet = |z: f32| {
            let corners = [[-1.0, -1.0, z], [3.0, -1.0, z], [-1.0, 3.0, z]];
            let p = Proto { verts: corners.map(|p| Vertex { p, n: [0.0, 0.0, 1.0], uv: [0.0; 2] }).to_vec(), tris: vec![[0, 1, 2]], tri_material: vec![0] };
            Plant::single(p, grey([0.5, 0.0, 0.0]))
        };
        let shown = |z: f32| mean(&Scene { triangles: &sheet(z), cells: vec![Placed { cells: &cells, m: Placement::IDENTITY }] }.averaged(&view(), 4, [0.0; 2]));
        let (before, behind) = (shown(1.0), shown(-1.0));
        assert!(before[1] < 1e-6 && before[0] > 0.0);
        assert!((behind[0] / before[0] - 0.5).abs() < 0.06 && behind[1] > 0.0 && behind[3] > 0.999);
    }
}
