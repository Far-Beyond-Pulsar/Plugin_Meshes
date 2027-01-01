//! The runtime march on the CPU, and the same views straight from the
//! triangles, with materials evaluated on the CPU: how the GPU's march and
//! baker are measured against their source.
//!
//! The march follows SmartImposter's `impostor.rint` (MIT License,
//! Copyright (c) 2026 SamG-Coder) in taking one stochastic view and one
//! coverage decision a sample. It goes through a view texel by texel, meets
//! each texel at that texel's own depth, and asks the next view where the
//! first hides what is behind its surface.

use crate::{Bvh, Hit, Mesh};
use glam::{Vec2, Vec3};
use helio_impostor_format::{
    frame_basis, frame_bounds, frame_dir, oct_decode, pick_frames, FrameBounds, Impostor,
    ViewMapping, MAP_COLOUR, MAP_DEPTH, MAP_NORMAL, MAP_SURFACE,
};
use rayon::prelude::*;

/// Where a ray met the mesh.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceHit {
    pub material: u32,
    pub position: Vec3,
    /// Interpolated vertex normal, unit length, turned with the face towards
    /// where the ray came from.
    pub normal: Vec3,
    pub uv: Vec2,
    /// How far `uv` moves across the ray's share of the view, along two
    /// axes: what a material reads its textures at.
    pub uv_footprint: [Vec2; 2],
}

/// What the surface is at a hit.
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfaceSample {
    /// False where a cut-out material has no surface: the ray goes on.
    pub opaque: bool,
    /// Linear base colour.
    pub albedo: Vec3,
}

/// The reference's materials, on the CPU.
pub trait Materials: Sync {
    fn evaluate(&self, hit: &SurfaceHit) -> SurfaceSample;
}

/// A ray through more cut-out layers than this is taken as having passed.
const MAX_LAYERS: u32 = 128;

fn hash(x: u32) -> u32 {
    let x = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    (x >> 22) ^ x
}

fn random(state: &mut u32) -> f32 {
    *state = hash(*state);
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

fn facing(normal: Vec3, view: Vec3) -> Vec3 {
    if normal.dot(view) < 0.0 {
        -normal
    } else {
        normal
    }
}

/// How far the UVs of a triangle move for a step of `offset` across a ray
/// along `direction` that meets its plane: the step carried along the ray onto
/// the plane (bounded where the ray runs along it).
fn uv_step(edges: [Vec3; 2], uvs: [Vec2; 2], face: Vec3, direction: Vec3, offset: Vec3) -> Vec2 {
    let facing = direction.dot(face);
    let facing = facing.abs().max(0.1).copysign(facing);
    let step = offset - direction * (offset.dot(face) / facing);
    let [e1, e2] = edges;
    let (a, b, c) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
    let det = a * c - b * b;
    if det <= f32::MIN_POSITIVE {
        return Vec2::ZERO;
    }
    let (p, q) = (step.dot(e1), step.dot(e2));
    uvs[0] * ((c * p - b * q) / det) + uvs[1] * ((a * q - b * p) / det)
}

/// The surface at `hit` of a ray along `direction` whose share of the view is
/// `spacing` wide.
fn surface_hit(mesh: &Mesh, hit: &Hit, direction: Vec3, spacing: f32) -> SurfaceHit {
    let t = hit.triangle as usize;
    let [a, b, c] = [0, 1, 2].map(|k| mesh.indices[t * 3 + k] as usize);
    let w = 1.0 - hit.u - hit.v;
    let (pa, pb, pc) = (mesh.positions[a], mesh.positions[b], mesh.positions[c]);
    let geometric = (pb - pa).cross(pc - pa).normalize_or_zero();
    let normal = (mesh.normals[a] * w + mesh.normals[b] * hit.u + mesh.normals[c] * hit.v)
        .try_normalize()
        .unwrap_or(geometric);
    // A face met from behind is seen as the drawers see a two-sided one.
    let back = geometric.dot(direction) > 0.0;
    let (right, up) = frame_basis(-direction);
    let edges = [pb - pa, pc - pa];
    let uv_edges = [mesh.uvs[b] - mesh.uvs[a], mesh.uvs[c] - mesh.uvs[a]];
    let uv_footprint =
        [right, up].map(|axis| uv_step(edges, uv_edges, geometric, direction, axis * spacing));
    SurfaceHit {
        material: mesh.materials[t],
        position: pa * w + pb * hit.u + pc * hit.v,
        normal: if back { -normal } else { normal },
        uv: mesh.uvs[a] * w + mesh.uvs[b] * hit.u + mesh.uvs[c] * hit.v,
        uv_footprint,
    }
}

/// The first surface each ray meets that its material calls opaque.
fn trace(
    mesh: &Mesh,
    bvh: &Bvh,
    materials: &dyn Materials,
    rays: &[(Vec3, Vec3, f32)],
    spacing: f32,
) -> Vec<Option<(SurfaceHit, SurfaceSample)>> {
    rays.par_iter()
        .map(|&(origin, direction, t_max)| {
            let (mut t_min, mut skip) = (0.0, u32::MAX);
            for _ in 0..MAX_LAYERS {
                let hit = bvh.intersect(origin, direction, t_min, t_max, skip)?;
                let surface = surface_hit(mesh, &hit, direction, spacing);
                let sample = materials.evaluate(&surface);
                if sample.opaque {
                    return Some((surface, sample));
                }
                (t_min, skip) = (hit.t, hit.triangle);
            }
            None
        })
        .collect()
}

/// How far behind a baked surface, in radii, a ray counts as hidden by it.
pub const SHELL: f32 = 0.12;
/// How deep a texel's surface is, in radii.
const THICKNESS: f32 = 0.012;
const MAX_TEXELS: u32 = 192;

/// A sample's surface.
#[derive(Clone, Copy, Debug)]
pub struct Shade {
    pub albedo: Vec3,
    pub occlusion: f32,
    /// One normal of the texel's distribution.
    pub normal: Vec3,
    /// Distance along the view ray.
    pub t: f32,
}

fn fetch(impostor: &Impostor, map: usize, level: u32, cell: [u32; 2], uv: Vec2) -> [f32; 4] {
    let d = &impostor.desc;
    let frame = [d.frame[0] >> level, d.frame[1] >> level];
    let width = (d.grid * frame[0]) as usize;
    // Bilinear inside the frame.
    let x = (uv.x * frame[0] as f32 - 0.5).clamp(0.0, (frame[0] - 1) as f32);
    let y = (uv.y * frame[1] as f32 - 0.5).clamp(0.0, (frame[1] - 1) as f32);
    let (x0, y0) = (x as u32, y as u32);
    let (x1, y1) = ((x0 + 1).min(frame[0] - 1), (y0 + 1).min(frame[1] - 1));
    let (fx, fy) = (x.fract(), y.fract());
    let at = |x: u32, y: u32| {
        impostor.levels[level as usize][map]
            [(cell[1] * frame[1] + y) as usize * width + (cell[0] * frame[0] + x) as usize]
    };
    let (a, b, c, e) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
    std::array::from_fn(|k| {
        let low = a[k] as f32 * (1.0 - fx) + b[k] as f32 * fx;
        let high = c[k] as f32 * (1.0 - fx) + e[k] as f32 * fx;
        (low * (1.0 - fy) + high * fy) / 255.0
    })
}

/// How a ray went through one view (`ImpostorWalk` in `impostor_march.wgsl`).
enum Walk {
    /// Where on the ray, and where in the view.
    Hit(f32, Vec2),
    /// Close behind a surface of the view, which does not hold what is there.
    Hidden,
    Missed,
}

/// `origin + direction * t` through view `cell`, texel by texel, front to back
/// (`impostor_walk`).
#[expect(clippy::too_many_arguments)]
fn walk(
    impostor: &Impostor,
    bounds: &[FrameBounds],
    level: u32,
    cell: [u32; 2],
    origin: Vec3,
    direction: Vec3,
    range: (f32, f32),
    threshold: f32,
) -> Walk {
    let d = &impostor.desc;
    let f = frame_dir(d.mapping, cell, d.grid);
    let (r, u) = frame_basis(f);
    let ext = d.half_extent();
    let scale = Vec2::new(0.5 / ext[0], 0.5 / ext[1]);
    let q = origin - d.center;
    // Frame-space coordinates are linear in t.
    let a = Vec3::new(
        q.dot(r) * scale.x + 0.5,
        q.dot(u) * scale.y + 0.5,
        q.dot(f) / d.radius,
    );
    let b = Vec3::new(
        direction.dot(r) * scale.x,
        direction.dot(u) * scale.y,
        direction.dot(f) / d.radius,
    );
    let Some((t0, t1)) = content_range(impostor, bounds, level, cell, a, b, range) else {
        return Walk::Missed;
    };
    let frame = [d.frame[0] >> level, d.frame[1] >> level];
    let size = Vec2::new(frame[0] as f32, frame[1] as f32);
    let width = (d.grid * frame[0]) as usize;
    let from = (a + b * t0).truncate() * size;
    let across = b.truncate() * (t1 - t0) * size;
    let (z0, dz) = (a.z + b.z * t0, b.z * (t1 - t0));
    let ahead = across.cmpge(Vec2::ZERO);
    let turn = Vec2::select(ahead, Vec2::ONE, Vec2::NEG_ONE);
    let pace = across.abs().max(Vec2::splat(1e-6)).recip();
    let mut texel = from.floor();
    let mut enter = z0;
    let mut hidden = false;
    for _ in 0..MAX_TEXELS {
        let next = Vec2::select(ahead, texel + 1.0 - from, from - texel) * pace;
        let at = next.min_element().min(1.0);
        let leave = z0 + dz * at;
        if texel.cmpge(Vec2::ZERO).all() && texel.cmplt(size).all() {
            let (x, y) = (texel.x as usize, texel.y as usize);
            let stored = impostor.levels[level as usize][MAP_DEPTH][(cell[1] * frame[1]) as usize
                * width
                + y * width
                + (cell[0] * frame[0]) as usize
                + x];
            let depth = stored[0] as f32 / 255.0 * 2.0 - 1.0;
            let covered = stored[1] as f32 / 255.0;
            let near = enter.max(leave);
            if covered > threshold && enter.min(leave) <= depth && near >= depth - SHELL {
                if near >= depth - THICKNESS {
                    let met = depth.clamp(enter.min(leave), near);
                    let share = if dz.abs() < 1e-9 {
                        at
                    } else {
                        ((met - z0) / dz).clamp(0.0, at)
                    };
                    let t = t0 + (t1 - t0) * share;
                    return Walk::Hit(t, (a + b * t).truncate());
                }
                hidden = true;
            }
        }
        if at >= 1.0 {
            break;
        }
        enter = leave;
        if next.x < next.y {
            texel.x += turn.x;
        } else {
            texel.y += turn.y;
        }
    }
    if hidden {
        Walk::Hidden
    } else {
        Walk::Missed
    }
}

/// The part of the frame-space ray `a + b t` within `range` that can meet
/// view `cell`'s content (`impostor_content_range` in `impostor_march.wgsl`):
/// its covered texels padded by two texels of `level`, and its depths with the
/// shell behind them and two levels of 255 either side.
fn content_range(
    impostor: &Impostor,
    bounds: &[FrameBounds],
    level: u32,
    cell: [u32; 2],
    a: Vec3,
    b: Vec3,
    range: (f32, f32),
) -> Option<(f32, f32)> {
    let d = &impostor.desc;
    let fb = bounds.get((cell[1] * d.grid + cell[0]) as usize)?;
    let pad =
        Vec2::new(d.frame[0] as f32, d.frame[1] as f32).recip() * (2.0 * (1u32 << level) as f32);
    let lo = Vec3::new(
        fb.uv_min[0] - pad.x,
        fb.uv_min[1] - pad.y,
        fb.depth_min - SHELL - 0.03,
    );
    let hi = Vec3::new(
        fb.uv_max[0] + pad.x,
        fb.uv_max[1] + pad.y,
        fb.depth_max + 0.03,
    );
    let step = Vec3::select(b.abs().cmplt(Vec3::splat(1e-20)), Vec3::splat(1e-20), b);
    let inverse = step.recip();
    let (p, q) = ((lo - a) * inverse, (hi - a) * inverse);
    let t0 = range.0.max(p.min(q).max_element());
    let t1 = range.1.min(p.max(q).min_element());
    (t0 < t1).then_some((t0, t1))
}

fn slab(min: Vec3, max: Vec3, origin: Vec3, direction: Vec3) -> Option<(f32, f32)> {
    let inverse = direction.recip();
    let (a, b) = ((min - origin) * inverse, (max - origin) * inverse);
    let near = a.min(b).max_element().max(0.0);
    let far = a.max(b).min_element();
    (near < far).then_some((near, far))
}

/// One normal of a texel whose normals average to `axis * length`: uniform on
/// the cap around `axis` with that mean. Lighting one averaged normal instead
/// darkens foliage by up to a quarter; this keeps the mean over frames.
fn spread_normal(axis: Vec3, length: f32, random: [f32; 2]) -> Vec3 {
    let axis = axis.normalize_or_zero();
    let cos = 1.0 - random[0] * (2.0 - 2.0 * length.clamp(0.0, 1.0));
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    let phi = std::f32::consts::TAU * random[1];
    let (x, y) = axis.any_orthonormal_pair();
    axis * cos + (x * phi.cos() + y * phi.sin()) * sin
}

/// The one texel of `map` under `uv`, as `impostor_normal_texel` reads it.
fn texel(impostor: &Impostor, map: usize, level: u32, cell: [u32; 2], uv: Vec2) -> [f32; 4] {
    let d = &impostor.desc;
    let frame = [d.frame[0] >> level, d.frame[1] >> level];
    let x = ((uv.x * frame[0] as f32) as u32).min(frame[0] - 1);
    let y = ((uv.y * frame[1] as f32) as u32).min(frame[1] - 1);
    let width = (d.grid * frame[0]) as usize;
    impostor.levels[level as usize][map]
        [(cell[1] * frame[1] + y) as usize * width + (cell[0] * frame[0] + x) as usize]
        .map(|v| v as f32 / 255.0)
}

fn shade(
    impostor: &Impostor,
    level: u32,
    cell: [u32; 2],
    uv: Vec2,
    t: f32,
    random: [f32; 2],
) -> Shade {
    let colour = fetch(impostor, MAP_COLOUR, level, cell, uv);
    // Unfiltered: a blend of two leaves' octahedral coordinates is no blend of
    // their directions.
    let n = texel(impostor, MAP_NORMAL, level, cell, uv);
    let spread = texel(impostor, MAP_SURFACE, level, cell, uv)[0];
    let root = Vec3::new(colour[0], colour[1], colour[2]);
    Shade {
        albedo: root * root,
        occlusion: colour[3],
        normal: spread_normal(
            oct_decode(ViewMapping::Sphere, Vec2::new(n[0], n[1])),
            spread,
            random,
        ),
        t,
    }
}

/// How the view of a pixel's sample is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reconstruction {
    /// One of the three views, by sharpened barycentric weight, then the others where it hides.
    Stochastic,
    /// The heaviest view first.
    Nearest,
}

/// One sample of the impostor along a ray. `bounds` are the atlas's
/// [`frame_bounds`] (what the runtime uploads beside it); `random` picks the view, the
/// coverage threshold and (two values) the normal.
pub fn sample(
    impostor: &Impostor,
    bounds: &[FrameBounds],
    level: u32,
    reconstruction: Reconstruction,
    origin: Vec3,
    direction: Vec3,
    random: [f32; 4],
) -> Option<Shade> {
    let d = &impostor.desc;
    // A texel of margin, so that flat meshes still have a box to march.
    let pad = Vec3::splat(2.0 * d.radius / d.square as f32);
    let range = slab(d.bounds_min - pad, d.bounds_max + pad, origin, direction)?;
    let picked = pick_frames(d.mapping, -direction, d.grid);
    let heavier = |a: usize, b: usize| if picked[a].1 >= picked[b].1 { a } else { b };
    let nearest = heavier(heavier(0, 1), 2);
    let first = match reconstruction {
        Reconstruction::Nearest => nearest,
        Reconstruction::Stochastic => {
            let sharpened = picked.map(|p| p.1.max(0.0).powi(4));
            let mut left = random[0] * sharpened.iter().sum::<f32>();
            let mut chosen = nearest;
            for (k, w) in sharpened.into_iter().enumerate() {
                if left < w {
                    chosen = k;
                    break;
                }
                left -= w;
            }
            chosen
        }
    };
    let second = heavier((first + 1) % 3, (first + 2) % 3);
    let threshold = 0.03 + 0.94 * random[1];
    for k in [first, second, 3 - first - second] {
        let cell = picked[k].0;
        match walk(
            impostor, bounds, level, cell, origin, direction, range, threshold,
        ) {
            Walk::Hit(t, uv) => {
                return Some(shade(impostor, level, cell, uv, t, [random[2], random[3]]))
            }
            Walk::Hidden => {}
            Walk::Missed => return None,
        }
    }
    None
}

/// An orthographic view of the whole mesh.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// From the mesh towards the viewer.
    pub direction: Vec3,
    /// Pixels a side.
    pub size: u32,
}

/// Per pixel, rows going up: covered fraction, and the surface averaged over
/// covered samples.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pixel {
    pub coverage: f32,
    pub albedo: Vec3,
    /// Sun plus sky on the surface.
    pub lit: Vec3,
}

fn light(albedo: Vec3, normal: Vec3, occlusion: f32, sun: Vec3) -> Vec3 {
    albedo * (2.2 * normal.dot(sun).max(0.0) + 0.55 * occlusion)
}

/// The ray of pixel `pixel` (row major) of `view`, `jitter` within it.
pub fn view_ray(view: &View, impostor: &Impostor, pixel: u32, jitter: Vec2) -> (Vec3, Vec3) {
    let d = &impostor.desc;
    let f = view.direction.normalize();
    let (r, u) = frame_basis(f);
    let uv = (Vec2::new((pixel % view.size) as f32, (pixel / view.size) as f32) + jitter)
        / view.size as f32
        - 0.5;
    (
        d.center + (r * uv.x + u * uv.y) * (2.0 * d.radius) + f * (2.0 * d.radius),
        -f,
    )
}

/// A pixel from its `count` samples (albedo, normal, occlusion of each hit),
/// lit by `sun` and a sky.
pub fn resolve(
    samples: impl Iterator<Item = Option<(Vec3, Vec3, f32)>>,
    count: u32,
    sun: Vec3,
) -> Pixel {
    let mut out = Pixel::default();
    let mut hits = 0.0;
    for (albedo, normal, occlusion) in samples.flatten() {
        hits += 1.0;
        out.albedo += albedo;
        out.lit += light(albedo, normal, occlusion, sun);
    }
    if hits > 0.0 {
        out.coverage = hits / count as f32;
        out.albedo /= hits;
        out.lit /= hits;
    }
    out
}

/// The mip level whose texels are no larger than the view's pixels.
pub fn level_for(impostor: &Impostor, view: &View) -> u32 {
    let d = &impostor.desc;
    let ratio = d.square as f32 / view.size as f32;
    (ratio.max(1.0).log2().floor() as u32).min(d.mips - 1)
}

/// `samples` jittered samples a pixel through the impostor: what a temporal
/// resolve of a still view converges to. One sample shows its raw noise.
pub fn render_impostor(
    impostor: &Impostor,
    view: &View,
    reconstruction: Reconstruction,
    samples: u32,
    sun: Vec3,
) -> Vec<Pixel> {
    let level = level_for(impostor, view);
    let bounds = frame_bounds(impostor);
    (0..view.size * view.size)
        .into_par_iter()
        .map(|p| {
            let mut state = hash(p ^ 0x5bd1_e995);
            resolve(
                (0..samples).map(|_| {
                    let jitter = Vec2::new(random(&mut state), random(&mut state));
                    let (origin, direction) = view_ray(view, impostor, p, jitter);
                    let xi = std::array::from_fn(|_| random(&mut state));
                    sample(
                        impostor,
                        &bounds,
                        level,
                        reconstruction,
                        origin,
                        direction,
                        xi,
                    )
                    .map(|s| (s.albedo, s.normal, s.occlusion))
                }),
                samples,
                sun,
            )
        })
        .collect()
}

/// The same view straight from the triangles. Occlusion is not traced here and
/// reads as one: compare with an atlas baked without occlusion rays.
pub fn render_mesh(
    mesh: &Mesh,
    bvh: &Bvh,
    materials: &dyn Materials,
    impostor: &Impostor,
    view: &View,
    samples: u32,
    sun: Vec3,
) -> Vec<Pixel> {
    let rays = (0..view.size * view.size).flat_map(|p| {
        let mut state = hash(p ^ 0x2545_f491);
        (0..samples)
            .map(|_| {
                let jitter = Vec2::new(random(&mut state), random(&mut state));
                let (origin, direction) = view_ray(view, impostor, p, jitter);
                (origin, direction, f32::INFINITY)
            })
            .collect::<Vec<_>>()
    });
    let f = view.direction.normalize();
    let spacing =
        2.0 * impostor.desc.radius / (view.size as f32 * (samples as f32).sqrt().max(1.0));
    trace(mesh, bvh, materials, &rays.collect::<Vec<_>>(), spacing)
        .chunks(samples as usize)
        .map(|chunk| {
            resolve(
                chunk.iter().map(|s| {
                    s.as_ref()
                        .map(|(hit, s)| (s.albedo, facing(hit.normal, f), 1.0))
                }),
                samples,
                sun,
            )
        })
        .collect()
}

/// How far an impostor view is from the mesh view.
#[derive(Clone, Copy, Debug, Default)]
pub struct Difference {
    /// Total coverage, impostor over mesh: silhouette density.
    pub coverage_ratio: f32,
    /// Mean absolute coverage difference over pixels either covers.
    pub coverage_error: f32,
    /// Mean lit luminance of covered pixels, impostor over mesh.
    pub luminance_ratio: f32,
}

pub fn difference(mesh: &[Pixel], impostor: &[Pixel]) -> Difference {
    let luminance = |v: &[Pixel]| {
        let (sum, weight) = v.iter().fold((0.0f64, 0.0f64), |(s, w), p| {
            let l = p.lit.dot(Vec3::new(0.2126, 0.7152, 0.0722));
            (s + (l * p.coverage) as f64, w + p.coverage as f64)
        });
        (sum / weight.max(1e-9), weight)
    };
    let ((ml, mw), (il, iw)) = (luminance(mesh), luminance(impostor));
    let (error, count) = mesh
        .iter()
        .zip(impostor)
        .filter(|(a, b)| a.coverage > 0.0 || b.coverage > 0.0)
        .fold((0.0f64, 0u32), |(e, n), (a, b)| {
            (e + (a.coverage - b.coverage).abs() as f64, n + 1)
        });
    Difference {
        coverage_ratio: (iw / mw.max(1e-9)) as f32,
        coverage_error: (error / count.max(1) as f64) as f32,
        luminance_ratio: (il / ml.max(1e-9)) as f32,
    }
}

#[cfg(test)]
mod normal_tests {
    use super::*;
    use helio_impostor_format::{oct_encode, ImpostorDesc, MAPS};

    /// Two leaves side by side, both facing down, their octahedral coordinates on
    /// opposite sides of the map: a read between them gives one of the two, never
    /// the blend of their coordinates, which faces up and takes a sun they do not.
    #[test]
    fn a_normal_between_two_texels_is_one_of_theirs() {
        let desc = ImpostorDesc {
            mapping: ViewMapping::Hemisphere,
            grid: 2,
            frame: [4, 4],
            square: 4,
            mips: 1,
            center: Vec3::ZERO,
            radius: 1.0,
            bounds_min: Vec3::splat(-1.0),
            bounds_max: Vec3::splat(1.0),
            emissive: 0.0,
            light_through: Default::default(),
        };
        let mut maps: [Vec<[u8; 4]>; MAPS] = std::array::from_fn(|_| vec![[0; 4]; 64]);
        let leaves = [
            Vec3::new(-1.0, -1.0, 0.0).normalize(),
            Vec3::new(1.0, -1.0, 0.0).normalize(),
        ];
        for (x, leaf) in leaves.into_iter().enumerate() {
            let n = oct_encode(ViewMapping::Sphere, leaf);
            let unorm = |v: f32| (v * 255.0 + 0.5) as u8;
            maps[MAP_NORMAL][8 + 1 + x] = [unorm(n.x), unorm(n.y), 0, 255];
            // One leaf a texel: no spread.
            maps[MAP_SURFACE][8 + 1 + x] = [255, 255, 0, 0];
        }
        let impostor = Impostor {
            desc,
            levels: vec![maps],
        };
        // Across the two texels' shared edge, in row 1.
        for (u, leaf) in [(0.49, leaves[0]), (0.51, leaves[1])] {
            let uv = Vec2::new(u, 0.375);
            let n = shade(&impostor, 0, [0, 0], uv, 0.0, [0.0, 0.0]).normal;
            assert!(n.dot(leaf) > 0.99, "{n} for {leaf}");
        }
    }
}
