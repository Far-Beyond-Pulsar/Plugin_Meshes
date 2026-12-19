//! The runtime march on the CPU, and the same views straight from the
//! triangles, with materials evaluated on the CPU: how the GPU's march and
//! baker are measured against their source.
//!
//! The march follows SmartImposter's `impostor.rint` (MIT License,
//! Copyright (c) 2026 SamG-Coder): front crossings only, a foliage shell
//! behind the surface, one coverage decision per crossing.

use crate::{Bvh, Hit, Mesh};
use glam::{Vec2, Vec3};
use helio_impostor_format::{
    frame_basis, frame_bounds, frame_dir, oct_decode, pick_frames, CoarseDepth, FrameBounds, Impostor, Skip,
    ViewMapping, COARSE_TOP, MAP_COLOUR, MAP_DEPTH, MAP_NORMAL, MAP_SURFACE,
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

/// Depth of the solid behind a baked surface, in radii.
pub const SHELL: f32 = 0.12;
const MAX_STEPS: u32 = 40;
const REFINE_STEPS: u32 = 6;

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

/// What a march read: the atlas depth samples of its steps (a crossing's
/// refinement not counted) and the skip grid cells it looked up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MarchWork {
    pub samples: u32,
    pub lookups: u32,
}

/// March `origin + direction * t` against view `cell`, with the atlas's skip
/// grids when `coarse` has them (`impostor_trace_lod` in `impostor_march.wgsl`,
/// statement for statement).
#[allow(clippy::too_many_arguments)]
fn march(
    impostor: &Impostor,
    bounds: &[FrameBounds],
    coarse: Option<&CoarseDepth>,
    work: &mut MarchWork,
    level: u32,
    cell: [u32; 2],
    origin: Vec3,
    direction: Vec3,
    range: (f32, f32),
    threshold: f32,
) -> Option<(f32, Vec2)> {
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
    let (t0, t1) = content_range(impostor, bounds, level, cell, a, b, range)?;
    let inside = |s: Vec3| (0.0..=1.0).contains(&s.x) && (0.0..=1.0).contains(&s.y);
    let solid = |s: Vec3| {
        if !inside(s) {
            return false;
        }
        let texel = fetch(impostor, MAP_DEPTH, level, cell, s.truncate());
        let depth = texel[0] * 2.0 - 1.0;
        texel[1] > 0.02 && s.z <= depth && s.z >= depth - SHELL
    };
    // No step crosses most of the shell in depth.
    let span = b.z.abs() * (t1 - t0);
    let steps = ((span / (0.8 * SHELL)).ceil() as u32).clamp(6, MAX_STEPS);
    let dt = (t1 - t0) / steps as f32;
    let mut previous = t0;
    let mut was_solid = false;
    // The loop is the march whatever the grids hold: a sample they show
    // cannot be solid is taken as not solid without reading the atlas.
    let grids = coarse.and_then(|coarse| coarse.grids(level).map(|grids| (coarse, grids)));
    let mut free_end = 0u32;
    let (mut top_until, mut fine_until) = (-1e30f32, -1e30f32);
    for i in 0..=steps {
        let t = t0 + dt * i as f32;
        let mut known_free = i < free_end;
        if let Some((coarse, (fine, top))) = grids.filter(|_| !known_free && t > fine_until) {
            if inside(a + b * t) {
                let mut skip = Skip::default();
                if t > top_until {
                    skip = coarse.test(d, level, cell, top, coarse.cell * COARSE_TOP, a, b, t, t1, SHELL);
                    work.lookups += 1;
                    if !skip.free {
                        top_until = skip.until;
                    }
                }
                if !skip.free {
                    skip = coarse.test(d, level, cell, fine, coarse.cell, a, b, t, t1, SHELL);
                    work.lookups += 1;
                    if !skip.free {
                        fine_until = skip.until;
                    }
                }
                if skip.free {
                    // Every sample up to `until`, this one included.
                    let last = (((skip.until - t0) / dt).clamp(0.0, steps as f32) as u32).clamp(i, steps);
                    free_end = last + 1;
                    known_free = true;
                    if free_end > steps {
                        break;
                    }
                }
            }
        }
        let is_solid = !known_free && {
            work.samples += 1;
            solid(a + b * t)
        };
        // Only a free-to-solid crossing is a surface: a ray that enters the
        // box behind the baked depth would otherwise hit extruded walls.
        if is_solid && !was_solid && i > 0 {
            let (mut low, mut high) = (previous, t);
            for _ in 0..REFINE_STEPS {
                let mid = 0.5 * (low + high);
                if solid(a + b * mid) {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            let s = a + b * high;
            if fetch(impostor, MAP_DEPTH, level, cell, s.truncate())[1] > threshold {
                return Some((high, s.truncate()));
            }
        }
        was_solid = is_solid;
        previous = t;
    }
    None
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
    let pad = Vec2::new(d.frame[0] as f32, d.frame[1] as f32).recip() * (2.0 * (1u32 << level) as f32);
    let lo = Vec3::new(fb.uv_min[0] - pad.x, fb.uv_min[1] - pad.y, fb.depth_min - SHELL - 0.03);
    let hi = Vec3::new(fb.uv_max[0] + pad.x, fb.uv_max[1] + pad.y, fb.depth_max + 0.03);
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

fn shade(
    impostor: &Impostor,
    level: u32,
    cell: [u32; 2],
    uv: Vec2,
    t: f32,
    random: [f32; 2],
) -> Shade {
    let colour = fetch(impostor, MAP_COLOUR, level, cell, uv);
    let n = fetch(impostor, MAP_NORMAL, level, cell, uv);
    let surface = fetch(impostor, MAP_SURFACE, level, cell, uv);
    let root = Vec3::new(colour[0], colour[1], colour[2]);
    Shade {
        albedo: root * root,
        occlusion: colour[3],
        normal: spread_normal(
            oct_decode(ViewMapping::Sphere, Vec2::new(n[0], n[1])),
            surface[0],
            random,
        ),
        t,
    }
}

/// How the view of a pixel's sample is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reconstruction {
    /// One of the three views, by sharpened barycentric weight.
    Stochastic,
    /// The heaviest view only.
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
    sample_skipping(impostor, bounds, None, level, reconstruction, origin, direction, random).0
}

/// [`sample`] with the atlas's skip grids (`None`: without), and what the
/// march read. The sample is the same with and without them.
#[allow(clippy::too_many_arguments)]
pub fn sample_skipping(
    impostor: &Impostor,
    bounds: &[FrameBounds],
    coarse: Option<&CoarseDepth>,
    level: u32,
    reconstruction: Reconstruction,
    origin: Vec3,
    direction: Vec3,
    random: [f32; 4],
) -> (Option<Shade>, MarchWork) {
    let mut work = MarchWork::default();
    let shade = sample_counted(impostor, bounds, coarse, &mut work, level, reconstruction, origin, direction, random);
    (shade, work)
}

#[allow(clippy::too_many_arguments)]
fn sample_counted(
    impostor: &Impostor,
    bounds: &[FrameBounds],
    coarse: Option<&CoarseDepth>,
    work: &mut MarchWork,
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
    let nearest = picked
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("three views")
        .0;
    let cell = match reconstruction {
        Reconstruction::Nearest => nearest,
        Reconstruction::Stochastic => {
            let sharpened = picked.map(|p| p.1.max(0.0).powi(4));
            let mut left = random[0] * sharpened.iter().sum::<f32>();
            let mut chosen = nearest;
            for (p, w) in picked.iter().zip(sharpened) {
                if left < w {
                    chosen = p.0;
                    break;
                }
                left -= w;
            }
            chosen
        }
    };
    let threshold = 0.03 + 0.94 * random[1];
    let (t, uv) = march(impostor, bounds, coarse, work, level, cell, origin, direction, range, threshold)?;
    Some(shade(impostor, level, cell, uv, t, [random[2], random[3]]))
}

/// What [`check_skip`] found over its rays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkipCheck {
    pub rays: u32,
    pub hits: u32,
    /// Rays whose march read no atlas sample with the grids.
    pub dismissed: u32,
    /// Atlas depth samples of the marches' steps without the grids, and with.
    pub samples_plain: u64,
    pub samples_skipping: u64,
    /// Grid cells looked up.
    pub lookups: u64,
}

/// Marches `rays` random rays through the atlas's box, at every level it
/// has, with `coarse` and without, and holds the two to the same answer bit
/// for bit: the grids may only save reads. A ray the grids would wrongly
/// dismiss, or start past its hit, is a ray that answers differently. `Err`
/// names the first ray that does.
pub fn check_skip(
    impostor: &Impostor,
    bounds: &[FrameBounds],
    coarse: &CoarseDepth,
    rays: u32,
    seed: u32,
) -> Result<SkipCheck, String> {
    let d = &impostor.desc;
    let levels = (impostor.levels.len() as u32).min(d.mips).max(1);
    let one = |index: u32| -> Result<SkipCheck, String> {
        let mut state = hash(index ^ seed.wrapping_mul(0x9e37_79b9));
        let mut next = || random(&mut state);
        // From anywhere around (inside the box too), towards a point of the box.
        let y = 2.0 * next() - 1.0;
        let angle = std::f32::consts::TAU * next();
        let r = (1.0 - y * y).sqrt();
        let from = Vec3::new(r * angle.cos(), y, r * angle.sin());
        let origin = d.center + from * (d.radius * (0.2 + 4.0 * next()));
        let at = Vec3::new(next(), next(), next());
        let target = d.bounds_min + (d.bounds_max - d.bounds_min) * at;
        let direction = (target - origin).normalize_or(Vec3::NEG_Y);
        let xi = [next(), next(), next(), next()];
        let level = index % levels;
        let reconstruction = Reconstruction::Stochastic;
        let (plain, plain_work) = sample_skipping(impostor, bounds, None, level, reconstruction, origin, direction, xi);
        let (skipping, work) =
            sample_skipping(impostor, bounds, Some(coarse), level, reconstruction, origin, direction, xi);
        let bits = |shade: Option<Shade>| {
            shade.map(|s| (s.t.to_bits(), s.albedo.to_array().map(f32::to_bits), s.normal.to_array().map(f32::to_bits)))
        };
        if bits(plain) != bits(skipping) {
            return Err(format!(
                "ray {index} (level {level}, origin {origin}, direction {direction}, xi {xi:?}): {plain:?} without \
                 the skip grids, {skipping:?} with them"
            ));
        }
        if work.samples > plain_work.samples {
            return Err(format!("ray {index}: {} samples with the grids, {} without", work.samples, plain_work.samples));
        }
        Ok(SkipCheck {
            rays: 1,
            hits: u32::from(plain.is_some()),
            dismissed: u32::from(work.samples == 0),
            samples_plain: u64::from(plain_work.samples),
            samples_skipping: u64::from(work.samples),
            lookups: u64::from(work.lookups),
        })
    };
    (0..rays)
        .into_par_iter()
        .map(one)
        .try_reduce(SkipCheck::default, |a, b| {
            Ok(SkipCheck {
                rays: a.rays + b.rays,
                hits: a.hits + b.hits,
                dismissed: a.dismissed + b.dismissed,
                samples_plain: a.samples_plain + b.samples_plain,
                samples_skipping: a.samples_skipping + b.samples_skipping,
                lookups: a.lookups + b.lookups,
            })
        })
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
                    sample(impostor, &bounds, level, reconstruction, origin, direction, xi)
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
mod skip_tests {
    use super::*;
    use helio_impostor_format::ImpostorDesc;

    /// An atlas of blobs: in every view a few discs of leaves at their own
    /// depths with ragged coverage, on uncovered texels of one far depth, and
    /// the same picture at each level.
    fn blobs(mapping: ViewMapping, frame: [u32; 2], mips: u32) -> Impostor {
        let desc = ImpostorDesc {
            mapping,
            grid: 6,
            frame,
            square: frame[0].max(frame[1]),
            mips,
            center: Vec3::new(0.5, 4.0, -1.0),
            radius: 5.0,
            bounds_min: Vec3::new(-2.5, 0.0, -4.0),
            bounds_max: Vec3::new(3.5, 8.0, 2.0),
        };
        let levels = (0..mips)
            .map(|level| {
                let (fw, fh) = (frame[0] >> level, frame[1] >> level);
                let width = desc.grid * fw;
                let depth: Vec<[u8; 4]> = (0..desc.level_texels(level) as u32)
                    .map(|n| {
                        let (x, y) = (n % width, n / width);
                        let view = (y / fh) * desc.grid + x / fw;
                        let uv = Vec2::new(((x % fw) as f32 + 0.5) / fw as f32, ((y % fh) as f32 + 0.5) / fh as f32);
                        let mut texel = [20u8, 0, 0, 0];
                        for blob in 0..4u32 {
                            let mut state = hash(view * 16 + blob);
                            let centre = Vec2::new(0.2 + 0.6 * random(&mut state), 0.2 + 0.6 * random(&mut state));
                            let size = 0.05 + 0.15 * random(&mut state);
                            let depth = 60.0 + 150.0 * random(&mut state);
                            let from = (uv - centre).length() / size;
                            if from < 1.0 {
                                let ragged = hash(n ^ (level << 28) ^ (blob << 20)) % 256;
                                let coverage = ((1.0 - from) * 400.0).min(255.0) as u32 * (128 + ragged / 2) / 255;
                                if coverage as u8 >= texel[1] {
                                    texel = [(depth + 30.0 * (1.0 - from * from)) as u8, coverage as u8, 0, 0];
                                }
                            }
                        }
                        texel
                    })
                    .collect();
                let other = |value: u8| vec![[value; 4]; desc.level_texels(level)];
                [other(180), depth, other(128), other(200)]
            })
            .collect();
        Impostor { desc, levels }
    }

    #[test]
    fn the_skip_grids_change_no_sample_and_save_reads() {
        for (mapping, frame, mips) in [
            (ViewMapping::Hemisphere, [64, 64], 3),
            (ViewMapping::Sphere, [48, 80], 2),
            // Frames that are not whole cells, and a level smaller than a top cell.
            (ViewMapping::Hemisphere, [40, 20], 2),
        ] {
            let impostor = blobs(mapping, frame, mips);
            let bounds = frame_bounds(&impostor);
            let coarse = CoarseDepth::of(&impostor);
            let found = check_skip(&impostor, &bounds, &coarse, 200_000, 7).unwrap_or_else(|error| panic!("{error}"));
            println!("{frame:?}: {found:?}");
            assert!(found.hits > found.rays / 100, "the rays meet the blobs: {found:?}");
            assert!(found.hits < found.rays, "and miss them: {found:?}");
            assert!(found.dismissed > 0, "{found:?}");
            assert!(found.samples_skipping < found.samples_plain, "{found:?}");
        }
    }

    #[test]
    fn grids_that_hide_a_surface_are_caught() {
        // The check is only worth its name if wrong grids fail it: every cell emptied.
        let impostor = blobs(ViewMapping::Hemisphere, [64, 64], 2);
        let bounds = frame_bounds(&impostor);
        let mut coarse = CoarseDepth::of(&impostor);
        let header = 2 * impostor.desc.mips as usize;
        for word in &mut coarse.words[header..] {
            *word = 0x00ff_00ff;
        }
        assert!(check_skip(&impostor, &bounds, &coarse, 20_000, 7).is_err());
    }
}
