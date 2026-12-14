//! What an edit does to one placement's transform (`.agents/CLADE_EDITOR_PLAN.md`, section 5): the
//! move, turn, scale, re-seed and slide the Edit panel makes, and the gizmo's picking, with no UI.
//!
//! Every function takes a transform and gives a new one; nothing here changes a document. The
//! caller turns the result into an [`crate::edit::Edit`], so undo, the `.plantedit` file and the
//! orphan rule are the edit layer's. Re-seeding is deterministic: the same seed and the same
//! placement give the same turn, tilt and size.

use crate::document::Document;
use helio_clade_build::report::PieceKind;
use helio_clade_format::fnv1a64;
use helio_clade_format::source::Affine;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub const ALL: [Axis; 3] = [Axis::X, Axis::Y, Axis::Z];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn unit(self) -> [f32; 3] {
        let mut v = [0.0; 3];
        v[self.index()] = 1.0;
        v
    }
}

pub fn position(t: &Affine) -> [f32; 3] {
    [t[0][3], t[1][3], t[2][3]]
}

/// `t` moved by `delta` metres along a world axis.
pub fn translate(t: &Affine, axis: Axis, delta: f32) -> Affine {
    let mut out = *t;
    out[axis.index()][3] += delta;
    out
}

/// `t` standing at `to`, its turn and size unchanged.
pub fn place_at(t: &Affine, to: [f32; 3]) -> Affine {
    let mut out = *t;
    for (r, v) in to.iter().enumerate() {
        out[r][3] = *v;
    }
    out
}

fn mul3(a: [[f32; 3]; 3], b: [[f32; 4]; 3]) -> Affine {
    std::array::from_fn(|r| std::array::from_fn(|c| if c == 3 { b[r][3] } else { a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] }))
}

fn rot_y(deg: f32) -> [[f32; 3]; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

fn rot_x(deg: f32) -> [[f32; 3]; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}

fn rot_z(deg: f32) -> [[f32; 3]; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn mat3(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]))
}

/// `t` turned `degrees` about the vertical axis through its own origin.
pub fn turn(t: &Affine, degrees: f32) -> Affine {
    mul3(rot_y(degrees), *t)
}

/// `t` made `factor` times as large about its own origin.
pub fn scale(t: &Affine, factor: f32) -> Affine {
    let mut out = *t;
    for row in out.iter_mut() {
        for v in row.iter_mut().take(3) {
            *v *= factor;
        }
    }
    out
}

/// The size of a transform: the mean length of its columns.
pub fn size(t: &Affine) -> f32 {
    (0..3).map(|c| (t[0][c] * t[0][c] + t[1][c] * t[1][c] + t[2][c] * t[2][c]).sqrt()).sum::<f32>() / 3.0
}

/// How far a re-seed may tilt (degrees about x and z) and change the size (a share either way).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jitter {
    pub tilt_degrees: f32,
    pub size_share: f32,
}

impl Jitter {
    pub const DEFAULT: Self = Self { tilt_degrees: 4.0, size_share: 0.15 };
}

/// A new turn, tilt and size for the placement standing at `t`'s position, from `seed`: a random
/// turn about the vertical axis, a tilt within `jitter`, and the size `size(t)` changed by up to
/// the size share. The same seed and position always give the same transform.
pub fn reseed(t: &Affine, seed: u32, jitter: Jitter) -> Affine {
    let mut bytes = seed.to_le_bytes().to_vec();
    for v in position(t) {
        bytes.extend_from_slice(&((v * 1000.0).round() as i32).to_le_bytes());
    }
    let h = fnv1a64(&bytes);
    let unit = |shift: u32| ((h >> shift) & 0xffff) as f32 / 65535.0;
    let yaw = unit(0) * 360.0;
    let tilt = |shift: u32| (unit(shift) * 2.0 - 1.0) * jitter.tilt_degrees;
    let s = size(t).max(1e-4) * (1.0 + (unit(48) * 2.0 - 1.0) * jitter.size_share);
    let r = mat3(rot_y(yaw), mat3(rot_x(tilt(16)), rot_z(tilt(32))));
    [[r[0][0] * s, r[0][1] * s, r[0][2] * s, t[0][3]], [r[1][0] * s, r[1][1] * s, r[1][2] * s, t[1][3]], [r[2][0] * s, r[2][1] * s, r[2][2] * s, t[2][3]]]
}

/// The point at `fraction` (0 to 1) of the way along a polyline's length.
pub fn along(path: &[[f32; 3]], fraction: f32) -> Option<[f32; 3]> {
    let (&first, rest) = path.split_first()?;
    let lens: Vec<f32> = path.windows(2).map(|w| dist(w[0], w[1])).collect();
    let total: f32 = lens.iter().sum();
    if rest.is_empty() || total <= 1e-6 {
        return Some(first);
    }
    let mut left = fraction.clamp(0.0, 1.0) * total;
    for (i, (w, l)) in path.windows(2).zip(&lens).enumerate() {
        if left <= *l || i == lens.len() - 1 {
            let u = if *l > 0.0 { (left / l).clamp(0.0, 1.0) } else { 0.0 };
            return Some(std::array::from_fn(|i| w[0][i] + (w[1][i] - w[0][i]) * u));
        }
        left -= l;
    }
    path.last().copied()
}

/// Where along a polyline (0 to 1 of its length) the point nearest `p` lies.
pub fn fraction_of(path: &[[f32; 3]], p: [f32; 3]) -> f32 {
    let total: f32 = path.windows(2).map(|w| dist(w[0], w[1])).sum();
    if total <= 1e-6 {
        return 0.0;
    }
    let (mut best, mut best_d, mut walked) = (0.0f32, f32::MAX, 0.0f32);
    for w in path.windows(2) {
        let seg = [w[1][0] - w[0][0], w[1][1] - w[0][1], w[1][2] - w[0][2]];
        let l2 = seg.iter().map(|v| v * v).sum::<f32>();
        let u = if l2 > 0.0 { (((p[0] - w[0][0]) * seg[0] + (p[1] - w[0][1]) * seg[1] + (p[2] - w[0][2]) * seg[2]) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let q: [f32; 3] = std::array::from_fn(|i| w[0][i] + seg[i] * u);
        let d = dist(p, q);
        if d < best_d {
            best_d = d;
            best = (walked + l2.sqrt() * u) / total;
        }
        walked += l2.sqrt();
    }
    best
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The branch a placement can slide along: the centres of its prototype's bark tubes, in world
/// space, from the lowest up. Empty when there is no cooked file or the prototype has no tubes.
pub fn branch_path(doc: &Document, placement: usize) -> Vec<[f32; 3]> {
    let (Some(c), Some((proto, t))) = (doc.cooked.as_ref(), doc.placements().get(placement).copied()) else { return Vec::new() };
    let Some(proto) = c.plant.prototypes.get(proto as usize) else { return Vec::new() };
    let mut pts: Vec<[f32; 3]> = proto
        .pieces
        .iter()
        .filter(|p| c.pieces.get(p.mesh as usize).is_some_and(|m| m.kind == PieceKind::Tube))
        .filter_map(|p| {
            let m = c.plant.meshes.get(p.mesh as usize)?;
            let w = helio_clade_build::source::compose(&t, &p.transform);
            Some(std::array::from_fn(|r| w[r][0] * m.centre[0] + w[r][1] * m.centre[1] + w[r][2] * m.centre[2] + w[r][3]))
        })
        .collect();
    pts.sort_by(|a, b| a[1].total_cmp(&b[1]));
    pts
}

/// A placement as the stored foliage file packs it: where, how turned about the vertical axis, how
/// tilted about x and z (degrees), and how large.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub position: [f64; 3],
    pub yaw_degrees: f32,
    pub tilt_degrees: [f32; 2],
    pub scale: f32,
}

/// The pose of a transform (the preview writes these into its one-file layer).
pub fn pose(t: &Affine) -> Pose {
    let s = size(t).max(1e-6);
    // The columns are the axes of the plant: the second is its up.
    let (ux, uy, uz) = (t[0][1] / s, t[1][1] / s, t[2][1] / s);
    Pose {
        position: [f64::from(t[0][3]), f64::from(t[1][3]), f64::from(t[2][3])],
        yaw_degrees: t[0][2].atan2(t[0][0]).to_degrees(),
        tilt_degrees: [uz.atan2(uy).to_degrees(), (-ux).atan2(uy).to_degrees()],
        scale: s,
    }
}

/// A ray in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: [f32; 3],
    /// Unit length.
    pub dir: [f32; 3],
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// For the line through `o` along the unit `d` (a gizmo axis) and a ray: the distance between the
/// lines and the axis parameter of their closest points.
fn closest(o: [f32; 3], d: [f32; 3], ray: &Ray) -> Option<(f32, f32)> {
    let w = [o[0] - ray.origin[0], o[1] - ray.origin[1], o[2] - ray.origin[2]];
    let (b, dd, e) = (dot(d, ray.dir), dot(d, w), dot(ray.dir, w));
    let denom = 1.0 - b * b;
    if denom.abs() < 1e-6 {
        return None;
    }
    let s = (b * e - dd) / denom;
    let t = (e - b * dd) / denom;
    let pa: [f32; 3] = std::array::from_fn(|i| o[i] + d[i] * s);
    let pb: [f32; 3] = std::array::from_fn(|i| ray.origin[i] + ray.dir[i] * t);
    (t > 0.0).then(|| (dist(pa, pb), s))
}

/// The gizmo handle the ray picks: an axis from `origin`, `length` metres long, within `radius`
/// metres of the ray. The nearest to the ray wins.
pub fn pick_axis(ray: &Ray, origin: [f32; 3], length: f32, radius: f32) -> Option<Axis> {
    Axis::ALL
        .into_iter()
        .filter_map(|a| closest(origin, a.unit(), ray).filter(|(d, s)| *d <= radius && *s >= 0.0 && *s <= length).map(|(d, _)| (a, d)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(a, _)| a)
}

/// How far along `axis` a drag has moved the point that stood at `origin`, when the drag began with
/// `from` and now has `to` (rays through the pointer): metres, signed.
pub fn drag_along(axis: Axis, origin: [f32; 3], from: &Ray, to: &Ray) -> Option<f32> {
    Some(closest(origin, axis.unit(), to)?.1 - closest(origin, axis.unit(), from)?.1)
}

/// The preview's camera: where it stands and which way it looks (the renderer's own
/// `direction(yaw, pitch)`), with a vertical field of view. Picking and the gizmo's drawing both go
/// through it, so what is drawn is what is picked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub eye: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub fov_degrees: f32,
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let l = dot(v, v).sqrt().max(1e-9);
    [v[0] / l, v[1] / l, v[2] / l]
}

impl Camera {
    pub fn forward(&self) -> [f32; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [sy * cp, sp, -cy * cp]
    }

    fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let f = self.forward();
        let right = unit(cross(f, [0.0, 1.0, 0.0]));
        (f, right, cross(right, f))
    }

    /// The ray through a point of the viewport: `nx` and `ny` in -1..1 (left to right, bottom to top),
    /// `aspect` width over height.
    pub fn ray(&self, nx: f32, ny: f32, aspect: f32) -> Ray {
        let (f, right, up) = self.basis();
        let t = (self.fov_degrees.to_radians() * 0.5).tan();
        let d = unit(std::array::from_fn(|i| f[i] + right[i] * nx * aspect * t + up[i] * ny * t));
        Ray { origin: self.eye, dir: d }
    }

    /// Where a world point lands in the viewport (`nx`, `ny` as in [`Self::ray`]); `None` behind the eye.
    pub fn project(&self, p: [f32; 3], aspect: f32) -> Option<(f32, f32)> {
        let (f, right, up) = self.basis();
        let v = [p[0] - self.eye[0], p[1] - self.eye[1], p[2] - self.eye[2]];
        let depth = dot(v, f);
        if depth <= 1e-4 {
            return None;
        }
        let t = (self.fov_degrees.to_radians() * 0.5).tan();
        Some((dot(v, right) / (depth * t * aspect), dot(v, up) / (depth * t)))
    }
}

/// The gizmo's three handles as points to draw: per axis, `steps` points from the origin to `length`
/// metres along it (the last is the tip), projected; handles behind the eye give none.
pub fn gizmo_points(cam: &Camera, aspect: f32, origin: [f32; 3], length: f32, steps: usize) -> [Vec<(f32, f32)>; 3] {
    Axis::ALL.map(|a| {
        let u = a.unit();
        (1..=steps).filter_map(|i| cam.project(std::array::from_fn(|k| origin[k] + u[k] * length * i as f32 / steps as f32), aspect)).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: Affine = [[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 3.0]];

    #[test]
    fn moves_turns_and_scales_about_the_placements_own_origin() {
        let up = translate(&ID, Axis::Y, 0.5);
        assert_eq!(position(&up), [2.0, 0.5, 3.0]);
        assert_eq!(&place_at(&ID, [1.0, 1.0, 1.0])[0][3], &1.0);
        let t = turn(&ID, 90.0);
        assert_eq!(position(&t), position(&ID), "a turn keeps the position");
        assert!((t[0][2] - 1.0).abs() < 1e-6 && (t[2][0] + 1.0).abs() < 1e-6, "{t:?}");
        let big = scale(&ID, 2.0);
        assert_eq!((position(&big), size(&big)), (position(&ID), 2.0));
    }

    #[test]
    fn a_point_projects_where_its_ray_came_from_and_the_gizmo_is_picked_where_it_is_drawn() {
        let cam = Camera { eye: [3.0, 4.0, 10.0], yaw: 0.3, pitch: -0.25, fov_degrees: 60.0 };
        let aspect = 16.0 / 9.0;
        for (nx, ny) in [(0.0, 0.0), (0.7, -0.4), (-0.9, 0.8)] {
            let ray = cam.ray(nx, ny, aspect);
            let p: [f32; 3] = std::array::from_fn(|i| ray.origin[i] + ray.dir[i] * 7.5);
            let (px, py) = cam.project(p, aspect).unwrap();
            assert!((px - nx).abs() < 1e-4 && (py - ny).abs() < 1e-4, "{nx} {ny} -> {px} {py}");
        }
        // Behind the eye: nothing.
        let back: [f32; 3] = std::array::from_fn(|i| cam.eye[i] - cam.forward()[i] * 3.0);
        assert_eq!(cam.project(back, aspect), None);
        // A drawn handle point, picked from its own pixel, picks its axis.
        let origin = [0.0, 0.0, 0.0];
        for axis in Axis::ALL {
            let tip = std::array::from_fn(|k| origin[k] + axis.unit()[k] * 1.2);
            let (nx, ny) = cam.project(tip, aspect).unwrap();
            assert_eq!(pick_axis(&cam.ray(nx, ny, aspect), origin, 2.0, 0.05), Some(axis), "{axis:?}");
        }
        let pts = gizmo_points(&cam, aspect, origin, 2.0, 8);
        assert!(pts.iter().all(|p| p.len() == 8));
    }

    #[test]
    fn a_pose_reads_back_what_a_turn_and_a_size_made() {
        let t = scale(&turn(&ID, 30.0), 2.0);
        let p = pose(&t);
        assert_eq!(p.position, [2.0, 0.0, 3.0]);
        assert!((p.yaw_degrees - 30.0).abs() < 1e-3 && (p.scale - 2.0).abs() < 1e-5, "{p:?}");
        assert!(p.tilt_degrees.iter().all(|t| t.abs() < 1e-3));
    }

    #[test]
    fn a_reseed_is_deterministic_keeps_the_position_and_stays_within_its_jitter() {
        let a = reseed(&ID, 7, Jitter::DEFAULT);
        assert_eq!(a, reseed(&ID, 7, Jitter::DEFAULT));
        assert_ne!(a, reseed(&ID, 8, Jitter::DEFAULT));
        assert_eq!(position(&a), position(&ID));
        for seed in 0..200 {
            let r = reseed(&ID, seed, Jitter::DEFAULT);
            assert!((size(&r) - 1.0).abs() <= 0.15 + 1e-4, "seed {seed}: {}", size(&r));
            // The vertical axis stays within the tilt of vertical.
            let up = [r[0][1], r[1][1], r[2][1]];
            let len = dot(up, up).sqrt();
            assert!((up[1] / len).acos().to_degrees() <= 2.0 * 4.0 * 0.75 + 0.1, "seed {seed}");
        }
    }

    #[test]
    fn sliding_follows_the_polyline_by_length() {
        let path = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 1.0, 0.0]];
        assert_eq!(along(&path, 0.0), Some([0.0, 0.0, 0.0]));
        assert_eq!(along(&path, 1.0), Some([2.0, 1.0, 0.0]));
        let mid = along(&path, 0.5).unwrap();
        assert!((mid[0] - 0.5).abs() < 1e-5 && (mid[1] - 1.0).abs() < 1e-5, "{mid:?}");
        assert_eq!(along(&[], 0.5), None);
        assert_eq!(along(&path[..1], 0.5), Some(path[0]));
        for f in [0.0, 0.2, 0.5, 0.9, 1.0] {
            let p = along(&path, f).unwrap();
            assert!((fraction_of(&path, p) - f).abs() < 1e-4, "{f}");
        }
    }

    #[test]
    fn the_gizmo_picks_the_axis_the_pointer_is_on_and_a_drag_moves_along_it() {
        let o = [0.0, 0.0, 0.0];
        // A ray from above the x axis, looking down at (0.5, 0, 0).
        let ray = Ray { origin: [0.5, 5.0, 0.0], dir: [0.0, -1.0, 0.0] };
        assert_eq!(pick_axis(&ray, o, 1.0, 0.05), Some(Axis::X));
        // Past the handle's length, or far from every axis, picks nothing.
        assert_eq!(pick_axis(&Ray { origin: [1.5, 5.0, 0.0], dir: [0.0, -1.0, 0.0] }, o, 1.0, 0.05), None);
        assert_eq!(pick_axis(&Ray { origin: [0.5, 5.0, 0.5], dir: [0.0, -1.0, 0.0] }, o, 1.0, 0.05), None);
        // A pointer that moves 0.25 m along x moves the drag 0.25 m.
        let to = Ray { origin: [0.75, 5.0, 0.0], dir: [0.0, -1.0, 0.0] };
        assert!((drag_along(Axis::X, o, &ray, &to).unwrap() - 0.25).abs() < 1e-5);
        // A ray along the axis cannot drag it.
        assert_eq!(drag_along(Axis::X, o, &ray, &Ray { origin: [5.0, 0.0, 0.0], dir: [-1.0, 0.0, 0.0] }), None);
    }
}
