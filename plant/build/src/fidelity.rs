//! The plant fidelity measure (`docs/public/docs/engine-dev/geometry/clade.md`, section 1.2).
//!
//! A [`Plant`] is prototypes and placements: an asset authored as instances keeps its structure
//! (no expansion in memory: each placement is transformed while it is drawn), a flat mesh is one
//! prototype placed once. [`render`] rasterises it with `ss` x `ss` samples a pixel: depth test,
//! perspective-correct uv, the material's albedo texture (bilinear, wrapping) and alpha test, both
//! sides lit by one directional light plus a constant ambient term. [`compare`] measures a
//! representation's picture against the full plant's: coverage IoU, covered area, and the mean and
//! 99th percentile of the colour difference over the pixels either covers.
//!
//! The camera follows the engine's convention (forward `(sin yaw cos pitch, sin pitch, -cos yaw cos
//! pitch)`, y up). Distances are set the way the engine's hand-over is: by the plant's bounding
//! diameter as a share of the image height ([`camera_for`]).

use rayon::prelude::*;

pub type V3 = [f32; 3];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertex {
    pub p: V3,
    pub n: V3,
    pub uv: [f32; 2],
}

/// Geometry placed by [`Placement`]s. `tri_material` indexes [`Plant::materials`].
#[derive(Clone, Debug, Default)]
pub struct Proto {
    pub verts: Vec<Vertex>,
    pub tris: Vec<[u32; 3]>,
    pub tri_material: Vec<u32>,
}

/// One placed prototype: `world = m * [p, 1]` (rows of a 3x4 matrix, column vectors).
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub proto: u32,
    pub m: [[f32; 4]; 3],
}

impl Placement {
    pub const IDENTITY: [[f32; 4]; 3] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
}

/// Linear RGB and alpha, row-major, `v` = 0 at the first row.
#[derive(Clone, Debug)]
pub struct Texture {
    pub w: u32,
    pub h: u32,
    pub texels: Vec<[f32; 4]>,
}

impl Texture {
    /// An sRGB picture (RGBA, 8 bits) as linear texels, its longest side at most `most` (each texel the mean
    /// of what it covers).
    pub fn from_srgb8(rgba: &[u8], w: u32, h: u32, most: u32) -> Self {
        let k = w.max(h).div_ceil(most.max(1)).max(1);
        let (tw, th) = ((w / k).max(1), (h / k).max(1));
        let linear: Vec<f32> = (0..256).map(|v| srgb_to_linear(v as f32 / 255.0)).collect();
        let n = (k * k) as f32;
        let texels = (0..tw * th)
            .map(|i| {
                let mut sum = [0f32; 4];
                for y in 0..k {
                    for x in 0..k {
                        let at = 4
                            * ((i / tw * k + y).min(h - 1) as usize * w as usize
                                + (i % tw * k + x).min(w - 1) as usize);
                        for c in 0..3 {
                            sum[c] += linear[rgba[at + c] as usize];
                        }
                        sum[3] += f32::from(rgba[at + 3]) / 255.0;
                    }
                }
                sum.map(|v| v / n)
            })
            .collect();
        Self {
            w: tw,
            h: th,
            texels,
        }
    }

    /// Bilinear, wrapping.
    pub fn sample(&self, uv: [f32; 2]) -> [f32; 4] {
        let x = uv[0] * self.w as f32 - 0.5;
        let y = uv[1] * self.h as f32 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let at = |xi: i64, yi: i64| {
            let (xi, yi) = (
                xi.rem_euclid(self.w as i64) as usize,
                yi.rem_euclid(self.h as i64) as usize,
            );
            self.texels[yi * self.w as usize + xi]
        };
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (a, b, c, d) = (
            at(x0, y0),
            at(x0 + 1, y0),
            at(x0, y0 + 1),
            at(x0 + 1, y0 + 1),
        );
        std::array::from_fn(|k| {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bottom = c[k] + (d[k] - c[k]) * fx;
            top + (bottom - top) * fy
        })
    }
}

#[derive(Clone, Debug)]
pub struct Material {
    /// Linear albedo; `None` draws `tint` alone.
    pub albedo: Option<Texture>,
    /// Multiplies the albedo (linear).
    pub tint: V3,
    /// Samples whose albedo alpha is below this are not drawn (an alpha-tested cut-out).
    pub alpha_cutoff: Option<f32>,
    /// Test the albedo alpha against a per-sample, per-frame hash instead of a fixed cutoff
    /// (hashed alpha: over the resolved frames a texel covers its alpha's share of the samples).
    pub hashed_alpha: bool,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            albedo: None,
            tint: [0.5, 0.5, 0.5],
            alpha_cutoff: None,
            hashed_alpha: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Plant {
    pub protos: Vec<Proto>,
    pub placements: Vec<Placement>,
    pub materials: Vec<Material>,
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize(a: V3) -> V3 {
    let l = dot(a, a).sqrt().max(1e-20);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn transform_point(m: &[[f32; 4]; 3], p: V3) -> V3 {
    std::array::from_fn(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3])
}

/// The cofactor of the 3x3 part (the inverse transpose up to a positive scale when the
/// determinant is positive) and the determinant's sign.
fn normal_matrix(m: &[[f32; 4]; 3]) -> ([[f32; 3]; 3], f32) {
    let a = |r: usize, c: usize| m[r][c];
    let co = [
        [
            a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1),
            a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2),
            a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0),
        ],
        [
            a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2),
            a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0),
            a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1),
        ],
        [
            a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1),
            a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2),
            a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0),
        ],
    ];
    let det = a(0, 0) * co[0][0] + a(0, 1) * co[0][1] + a(0, 2) * co[0][2];
    (co, det.signum())
}

impl Plant {
    /// A flat mesh as a plant of one placement.
    pub fn single(proto: Proto, materials: Vec<Material>) -> Self {
        Self {
            protos: vec![proto],
            placements: vec![Placement {
                proto: 0,
                m: Placement::IDENTITY,
            }],
            materials,
        }
    }

    /// Triangles drawn (every placement expanded).
    pub fn triangles(&self) -> u64 {
        self.placements
            .iter()
            .map(|p| self.protos[p.proto as usize].tris.len() as u64)
            .sum()
    }

    /// Triangles stored (each prototype once).
    pub fn stored_triangles(&self) -> u64 {
        self.protos.iter().map(|p| p.tris.len() as u64).sum()
    }

    /// Axis-aligned bounds of every placed vertex.
    pub fn bounds(&self) -> (V3, V3) {
        let per_proto: Vec<(V3, V3)> = self
            .protos
            .iter()
            .map(|p| aabb(p.verts.iter().map(|v| v.p)))
            .collect();
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for pl in &self.placements {
            let (a, b) = per_proto[pl.proto as usize];
            if a[0] > b[0] {
                continue;
            }
            for k in 0..8 {
                let c = [
                    if k & 1 == 0 { a[0] } else { b[0] },
                    if k & 2 == 0 { a[1] } else { b[1] },
                    if k & 4 == 0 { a[2] } else { b[2] },
                ];
                let w = transform_point(&pl.m, c);
                for i in 0..3 {
                    lo[i] = lo[i].min(w[i]);
                    hi[i] = hi[i].max(w[i]);
                }
            }
        }
        (lo, hi)
    }

    /// Centre and radius of the sphere around [`Self::bounds`].
    pub fn sphere(&self) -> (V3, f32) {
        let (lo, hi) = self.bounds();
        let c = [
            (lo[0] + hi[0]) * 0.5,
            (lo[1] + hi[1]) * 0.5,
            (lo[2] + hi[2]) * 0.5,
        ];
        (c, dot(sub(hi, lo), sub(hi, lo)).sqrt() * 0.5)
    }
}

fn aabb(points: impl Iterator<Item = V3>) -> (V3, V3) {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in points {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    (lo, hi)
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: V3,
    pub yaw: f32,
    pub pitch: f32,
    /// Vertical field of view, radians.
    pub fov_y: f32,
}

impl Camera {
    pub fn forward(&self) -> V3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [sy * cp, sp, -cy * cp]
    }
    /// Pixels per unit at unit depth for an image `h` pixels high.
    pub fn scale(&self, h: u32) -> f32 {
        h as f32 / (2.0 * (self.fov_y * 0.5).tan())
    }
}

/// The camera looking at a sphere's centre from the distance at which its diameter is
/// `diameter_share` of the image height (the engine's impostor hand-over is a bounding width in
/// pixels, so a share of the height is the same distance at any resolution).
pub fn camera_for(
    center: V3,
    radius: f32,
    diameter_share: f32,
    yaw: f32,
    pitch: f32,
    fov_y: f32,
) -> Camera {
    let d = radius / (diameter_share * (fov_y * 0.5).tan());
    let f = Camera {
        eye: [0.0; 3],
        yaw,
        pitch,
        fov_y,
    }
    .forward();
    Camera {
        eye: [
            center[0] - f[0] * d,
            center[1] - f[1] * d,
            center[2] - f[2] * d,
        ],
        yaw,
        pitch,
        fov_y,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// Unit vector toward the light.
    pub to_light: V3,
    /// Share of the albedo lit regardless of the normal.
    pub ambient: f32,
}

impl Default for Light {
    /// The bench's sun (azimuth 35, elevation 38 degrees: `bench\cameras\forest_ref_layout.json`).
    fn default() -> Self {
        let (az, el) = (35f32.to_radians(), 38f32.to_radians());
        Self {
            to_light: [el.cos() * az.sin(), el.sin(), -el.cos() * az.cos()],
            ambient: 0.3,
        }
    }
}

/// A rendered picture: coverage 0..1 and colour in 8-bit sRGB levels (0..255, over black).
#[derive(Clone, Debug)]
pub struct Image {
    pub w: u32,
    pub h: u32,
    pub coverage: Vec<f32>,
    pub rgb: Vec<[f32; 3]>,
}

pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Renders `plant` from `cam` at `w` x `h` with `ss` x `ss` samples a pixel.
pub fn render(plant: &Plant, cam: &Camera, w: u32, h: u32, ss: u32, light: &Light) -> Image {
    render_jittered(plant, cam, w, h, ss, light, [0.0, 0.0])
}

/// The `i`-th offset of the R2 sequence in -0.5..0.5 (a low-discrepancy pixel jitter).
fn r2(i: u32) -> [f32; 2] {
    const G: f64 = 1.324_717_957_244_746;
    let (a1, a2) = (1.0 / G, 1.0 / (G * G));
    let x = (0.5 + a1 * i as f64).fract() as f32 - 0.5;
    let y = (0.5 + a2 * i as f64).fract() as f32 - 0.5;
    [x, y]
}

/// The picture a viewer sees after the temporal pass has gathered `frames` jittered frames
/// (R2 sub-pixel offsets, the frames averaged): without it a one-pixel comparison measures
/// aliasing (a quarter-pixel move of the plant itself reads as a different picture).
pub fn render_resolved(
    plant: &Plant,
    cam: &Camera,
    w: u32,
    h: u32,
    ss: u32,
    frames: u32,
    light: &Light,
) -> Image {
    let frames = frames.max(1);
    let mut acc = Image {
        w,
        h,
        coverage: vec![0.0; (w * h) as usize],
        rgb: vec![[0.0; 3]; (w * h) as usize],
    };
    for i in 0..frames {
        let jitter = if frames == 1 { [0.0, 0.0] } else { r2(i) };
        let img = render_jittered(plant, cam, w, h, ss, light, jitter);
        for k in 0..acc.coverage.len() {
            acc.coverage[k] += img.coverage[k] / frames as f32;
            for c in 0..3 {
                acc.rgb[k][c] += img.rgb[k][c] / frames as f32;
            }
        }
    }
    acc
}

/// A picture over time: what a still view resolves to, and how much a moving view flickers.
#[derive(Clone, Debug)]
pub struct Temporal {
    /// The jittered frames averaged ([`render_resolved`]'s picture).
    pub resolved: Image,
    /// Mean absolute change between consecutive frames, in 8-bit levels averaged over the three
    /// channels and the pixels the resolved picture covers, of a running mean that keeps
    /// [`MOVING_HISTORY_SAMPLES`] samples of history (what the temporal pass holds once the view
    /// moves by a pixel a frame), measured after as many frames again of warm-up.
    pub flicker: f64,
}

/// History a moving view keeps, in samples (the temporal pass's cap for a pixel of motion a
/// frame): its running mean takes `1 / (1 + this)` of each new frame.
pub const MOVING_HISTORY_SAMPLES: f32 = 4.0;

/// [`render_resolved`] where the drawn plant may change every frame (`plant_for(frame)`: a
/// representation whose thinning rotates with the frame index), and its flicker ([`Temporal`]).
pub fn render_temporal(
    plant_for: &(dyn Fn(u32) -> Plant + Sync),
    cam: &Camera,
    w: u32,
    h: u32,
    ss: u32,
    frames: u32,
    light: &Light,
) -> Temporal {
    let frames = frames.max(1);
    let n = (w * h) as usize;
    let mut acc = Image {
        w,
        h,
        coverage: vec![0.0; n],
        rgb: vec![[0.0; 3]; n],
    };
    let mut ema: Vec<[f32; 3]> = Vec::new();
    let (mut change, mut changes) = (vec![0f64; n], 0u32);
    let alpha = 1.0 / (1.0 + MOVING_HISTORY_SAMPLES);
    let warm = (MOVING_HISTORY_SAMPLES as u32 * 2).min(frames / 2);
    for i in 0..frames {
        let jitter = if frames == 1 { [0.0, 0.0] } else { r2(i) };
        let img = render_jittered(&plant_for(i), cam, w, h, ss, light, jitter);
        for k in 0..n {
            acc.coverage[k] += img.coverage[k] / frames as f32;
            for c in 0..3 {
                acc.rgb[k][c] += img.rgb[k][c] / frames as f32;
            }
        }
        if ema.is_empty() {
            ema = img.rgb.clone();
            continue;
        }
        for k in 0..n {
            let next: [f32; 3] =
                std::array::from_fn(|c| ema[k][c] + (img.rgb[k][c] - ema[k][c]) * alpha);
            if i > warm {
                change[k] += ((next[0] - ema[k][0]).abs()
                    + (next[1] - ema[k][1]).abs()
                    + (next[2] - ema[k][2]).abs()) as f64
                    / 3.0;
            }
            ema[k] = next;
        }
        if i > warm {
            changes += 1;
        }
    }
    let covered: Vec<usize> = (0..n).filter(|&k| acc.coverage[k] > 0.0).collect();
    let flicker = if covered.is_empty() || changes == 0 {
        0.0
    } else {
        covered.iter().map(|&k| change[k]).sum::<f64>() / (covered.len() as f64 * changes as f64)
    };
    Temporal {
        resolved: acc,
        flicker,
    }
}

/// A hash of a sample and a frame in 0..1 (the threshold of hashed alpha).
fn sample_hash(x: u32, y: u32, seed: u32) -> f32 {
    let mut h =
        x.wrapping_mul(0x8da6_b343) ^ y.wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Rasterises `plant` at `w * ss` x `h * ss` samples moved by `jitter` pixels: the depth (view
/// distance along the forward axis, infinite where nothing is drawn) and lit colour of each sample.
fn raster(
    plant: &Plant,
    cam: &Camera,
    w: u32,
    h: u32,
    ss: u32,
    light: &Light,
    jitter: [f32; 2],
) -> (Vec<f32>, Vec<[f32; 3]>) {
    let frame_seed = jitter[0].to_bits() ^ jitter[1].to_bits().rotate_left(16);
    let (sw, sh) = (w * ss, h * ss);
    let f = cam.forward();
    let right = normalize(cross(f, [0.0, 1.0, 0.0]));
    let up = cross(right, f);
    let scale = cam.scale(sh);
    let n = (sw * sh) as usize;
    let mut depth = vec![f32::INFINITY; n];
    let mut colour = vec![[0f32; 3]; n];
    let near = 0.01f32;
    let half_w = sw as f32 * 0.5 + jitter[0] * ss as f32;
    let half_h = sh as f32 * 0.5 + jitter[1] * ss as f32;
    // Per prototype: the bounding sphere in its own space, so placements off screen cost one test.
    let spheres: Vec<(V3, f32)> = plant
        .protos
        .iter()
        .map(|p| {
            let (lo, hi) = aabb(p.verts.iter().map(|v| v.p));
            (
                [
                    (lo[0] + hi[0]) * 0.5,
                    (lo[1] + hi[1]) * 0.5,
                    (lo[2] + hi[2]) * 0.5,
                ],
                dot(sub(hi, lo), sub(hi, lo)).sqrt() * 0.5,
            )
        })
        .collect();
    let tan_x = half_w / scale;
    let tan_y = half_h / scale;
    let mut screen: Vec<[f32; 3]> = Vec::new();
    let mut world_n: Vec<V3> = Vec::new();
    for pl in &plant.placements {
        let proto = &plant.protos[pl.proto as usize];
        if proto.tris.is_empty() {
            continue;
        }
        let (c, r) = spheres[pl.proto as usize];
        let wc = transform_point(&pl.m, c);
        let col_len = |k: usize| {
            (pl.m[0][k] * pl.m[0][k] + pl.m[1][k] * pl.m[1][k] + pl.m[2][k] * pl.m[2][k]).sqrt()
        };
        let wr = r * col_len(0).max(col_len(1)).max(col_len(2));
        let d = sub(wc, cam.eye);
        let z = dot(d, f);
        if z + wr < near {
            continue;
        }
        let (x, y) = (dot(d, right), dot(d, up));
        let slack = wr
            * (1.0 + tan_x * tan_x)
                .sqrt()
                .max((1.0 + tan_y * tan_y).sqrt());
        if x.abs() > z * tan_x + slack || y.abs() > z * tan_y + slack {
            continue;
        }
        let (nm, sign) = normal_matrix(&pl.m);
        screen.clear();
        world_n.clear();
        for v in &proto.verts {
            let p = transform_point(&pl.m, v.p);
            let d = sub(p, cam.eye);
            let z = dot(d, f);
            screen.push([
                half_w + dot(d, right) / z * scale,
                half_h - dot(d, up) / z * scale,
                z,
            ]);
            let nn: V3 = std::array::from_fn(|r| {
                (nm[r][0] * v.n[0] + nm[r][1] * v.n[1] + nm[r][2] * v.n[2]) * sign
            });
            world_n.push(nn);
        }
        for (ti, t) in proto.tris.iter().enumerate() {
            let s = [
                screen[t[0] as usize],
                screen[t[1] as usize],
                screen[t[2] as usize],
            ];
            if s.iter().any(|p| p[2] < near) {
                continue;
            }
            let area = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1])
                - (s[1][1] - s[0][1]) * (s[2][0] - s[0][0]);
            if area.abs() < 1e-12 {
                continue;
            }
            let x0 = s
                .iter()
                .map(|p| p[0])
                .fold(f32::INFINITY, f32::min)
                .floor()
                .max(0.0) as i32;
            let x1 = s
                .iter()
                .map(|p| p[0])
                .fold(f32::NEG_INFINITY, f32::max)
                .ceil()
                .min(sw as f32) as i32;
            let y0 = s
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min)
                .floor()
                .max(0.0) as i32;
            let y1 = s
                .iter()
                .map(|p| p[1])
                .fold(f32::NEG_INFINITY, f32::max)
                .ceil()
                .min(sh as f32) as i32;
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            let mat = plant
                .materials
                .get(proto.tri_material.get(ti).copied().unwrap_or(0) as usize);
            let verts = [
                &proto.verts[t[0] as usize],
                &proto.verts[t[1] as usize],
                &proto.verts[t[2] as usize],
            ];
            let ns = [
                world_n[t[0] as usize],
                world_n[t[1] as usize],
                world_n[t[2] as usize],
            ];
            let iz = [1.0 / s[0][2], 1.0 / s[1][2], 1.0 / s[2][2]];
            for y in y0..y1 {
                for x in x0..x1 {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 =
                        ((s[1][0] - px) * (s[2][1] - py) - (s[1][1] - py) * (s[2][0] - px)) / area;
                    let w1 =
                        ((s[2][0] - px) * (s[0][1] - py) - (s[2][1] - py) * (s[0][0] - px)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let inv = w0 * iz[0] + w1 * iz[1] + w2 * iz[2];
                    let z = 1.0 / inv;
                    let i = (y as u32 * sw + x as u32) as usize;
                    if z >= depth[i] {
                        continue;
                    }
                    // Perspective-correct weights.
                    let b = [w0 * iz[0] * z, w1 * iz[1] * z, w2 * iz[2] * z];
                    let uv = [
                        verts[0].uv[0] * b[0] + verts[1].uv[0] * b[1] + verts[2].uv[0] * b[2],
                        verts[0].uv[1] * b[0] + verts[1].uv[1] * b[1] + verts[2].uv[1] * b[2],
                    ];
                    let (albedo, alpha) = match mat {
                        Some(m) => {
                            let t = m.albedo.as_ref().map(|t| t.sample(uv)).unwrap_or([1.0; 4]);
                            let test = if m.hashed_alpha {
                                Some((t[3], sample_hash(x as u32, y as u32, frame_seed)))
                            } else {
                                m.alpha_cutoff.map(|c| (t[3], c))
                            };
                            ([t[0] * m.tint[0], t[1] * m.tint[1], t[2] * m.tint[2]], test)
                        }
                        None => ([0.5; 3], None),
                    };
                    if let Some((a, cutoff)) = alpha {
                        if a < cutoff {
                            continue;
                        }
                    }
                    let mut nn: V3 = normalize(std::array::from_fn(|k| {
                        ns[0][k] * b[0] + ns[1][k] * b[1] + ns[2][k] * b[2]
                    }));
                    if dot(nn, f) > 0.0 {
                        nn = [-nn[0], -nn[1], -nn[2]];
                    }
                    let lit =
                        light.ambient + (1.0 - light.ambient) * dot(nn, light.to_light).max(0.0);
                    depth[i] = z;
                    colour[i] = [albedo[0] * lit, albedo[1] * lit, albedo[2] * lit];
                }
            }
        }
    }
    (depth, colour)
}

/// [`render`] with the image moved by `jitter` pixels (of the final image).
pub fn render_jittered(
    plant: &Plant,
    cam: &Camera,
    w: u32,
    h: u32,
    ss: u32,
    light: &Light,
    jitter: [f32; 2],
) -> Image {
    let (depth, colour) = raster(plant, cam, w, h, ss, light, jitter);
    let sw = w * ss;
    let mut coverage = vec![0f32; (w * h) as usize];
    let mut rgb = vec![[0f32; 3]; (w * h) as usize];
    let samples = (ss * ss) as f32;
    for y in 0..h {
        for x in 0..w {
            let (mut hit, mut sum) = (0u32, [0f32; 3]);
            for sy in 0..ss {
                for sx in 0..ss {
                    let i = ((y * ss + sy) * sw + x * ss + sx) as usize;
                    if depth[i].is_finite() {
                        hit += 1;
                        for k in 0..3 {
                            sum[k] += colour[i][k];
                        }
                    }
                }
            }
            let o = (y * w + x) as usize;
            coverage[o] = hit as f32 / samples;
            // Resolve in linear light over a black background, then encode.
            rgb[o] = std::array::from_fn(|k| linear_to_srgb(sum[k] / samples) * 255.0);
        }
    }
    Image {
        w,
        h,
        coverage,
        rgb,
    }
}

/// One picture finely sampled, from which the picture at any coarser pixel is read ([`Samples::image`]):
/// what a form looks like at many sizes for the cost of drawing it once.
pub struct Samples {
    side: u32,
    /// Per sample: whether anything is drawn there, and its colour, sRGB encoded.
    cells: Vec<[u8; 4]>,
}

/// `plant` from `cam` at `side` x `side` single samples.
pub fn samples(plant: &Plant, cam: &Camera, side: u32, light: &Light) -> Samples {
    let (depth, colour) = raster(plant, cam, side, side, 1, light, [0.0, 0.0]);
    let cells = depth
        .iter()
        .zip(&colour)
        .map(|(d, c)| {
            if d.is_finite() {
                [
                    255,
                    (linear_to_srgb(c[0]) * 255.0).round() as u8,
                    (linear_to_srgb(c[1]) * 255.0).round() as u8,
                    (linear_to_srgb(c[2]) * 255.0).round() as u8,
                ]
            } else {
                [0; 4]
            }
        })
        .collect();
    Samples { side, cells }
}

impl Samples {
    /// The picture with pixels of `k` x `k` samples, moved by `shift` samples right and down:
    /// coverage, and colour resolved in linear light over black, as [`render`]'s.
    pub fn image(&self, k: u32, shift: u32) -> Image {
        let linear: Vec<f32> = (0..256).map(|v| srgb_to_linear(v as f32 / 255.0)).collect();
        let w = (self.side + shift).div_ceil(k);
        let mut coverage = vec![0f32; (w * w) as usize];
        let mut rgb = vec![[0f32; 3]; (w * w) as usize];
        for y in 0..self.side {
            let row = &self.cells[(y * self.side) as usize..((y + 1) * self.side) as usize];
            let to = (y + shift) / k * w;
            for (x, c) in row.iter().enumerate().filter(|(_, c)| c[0] != 0) {
                let o = (to + (x as u32 + shift) / k) as usize;
                coverage[o] += 1.0;
                for (sum, &v) in rgb[o].iter_mut().zip(&c[1..]) {
                    *sum += linear[v as usize];
                }
            }
        }
        let n = (k * k) as f32;
        for (c, rgb) in coverage.iter_mut().zip(&mut rgb) {
            *c /= n;
            *rgb = rgb.map(|x| linear_to_srgb(x / n) * 255.0);
        }
        Image {
            w,
            h: w,
            coverage,
            rgb,
        }
    }
}

/// Which placements a hierarchical-depth occlusion test keeps, against the depth of `plant` itself
/// drawn from `cam` at `h` x `h` (one sample a pixel): per placement, its bounding sphere's screen
/// rectangle is tested at the pyramid level where it spans at most 2 x 2 texels (each texel the
/// farthest depth below it), and the placement is kept when any of them is farther than the
/// sphere's nearest point. This is the GPU cull's test with the current frame's depth (a two-phase
/// cull's result), so it says how much of a plant occlusion culling removes.
pub fn occlusion_survivors(plant: &Plant, cam: &Camera, h: u32) -> Vec<bool> {
    let (depth, _) = raster(plant, cam, h, h, 1, &Light::default(), [0.0, 0.0]);
    // Max-depth pyramid; level 0 is the image.
    let mut levels: Vec<(u32, Vec<f32>)> = vec![(h, depth)];
    while levels.last().unwrap().0 > 1 {
        let (s, prev) = levels.last().unwrap();
        let n = s.div_ceil(2);
        let at = |x: u32, y: u32| {
            if x < *s && y < *s {
                prev[(y * s + x) as usize]
            } else {
                f32::NEG_INFINITY
            }
        };
        let next = (0..n * n)
            .map(|i| {
                let (x, y) = (i % n * 2, i / n * 2);
                at(x, y)
                    .max(at(x + 1, y))
                    .max(at(x, y + 1))
                    .max(at(x + 1, y + 1))
            })
            .collect();
        levels.push((n, next));
    }
    let f = cam.forward();
    let right = normalize(cross(f, [0.0, 1.0, 0.0]));
    let up = cross(right, f);
    let scale = cam.scale(h);
    let spheres: Vec<(V3, f32)> = plant
        .protos
        .iter()
        .map(|p| {
            let (lo, hi) = aabb(p.verts.iter().map(|v| v.p));
            (
                [
                    (lo[0] + hi[0]) * 0.5,
                    (lo[1] + hi[1]) * 0.5,
                    (lo[2] + hi[2]) * 0.5,
                ],
                dot(sub(hi, lo), sub(hi, lo)).sqrt() * 0.5,
            )
        })
        .collect();
    plant
        .placements
        .iter()
        .map(|pl| {
            let (c, r) = spheres[pl.proto as usize];
            let col_len = |k: usize| {
                (pl.m[0][k] * pl.m[0][k] + pl.m[1][k] * pl.m[1][k] + pl.m[2][k] * pl.m[2][k]).sqrt()
            };
            let wr = r * col_len(0).max(col_len(1)).max(col_len(2));
            let d = sub(transform_point(&pl.m, c), cam.eye);
            let z = dot(d, f);
            let near_z = z - wr;
            if near_z <= 0.01 {
                return true;
            }
            let (sx, sy) = (
                h as f32 * 0.5 + dot(d, right) / z * scale,
                h as f32 * 0.5 - dot(d, up) / z * scale,
            );
            let rs = wr * scale / near_z + 1.0;
            let (x0, x1, y0, y1) = (
                (sx - rs).max(0.0),
                (sx + rs).min(h as f32 - 1.0),
                (sy - rs).max(0.0),
                (sy + rs).min(h as f32 - 1.0),
            );
            if x0 > x1 || y0 > y1 {
                return false;
            }
            let span = (x1 - x0).max(y1 - y0).max(1.0);
            let level = (span.log2().ceil() as usize).min(levels.len() - 1);
            let (s, tex) = &levels[level];
            let k = 1u32 << level;
            let (tx0, tx1, ty0, ty1) = (
                x0 as u32 / k,
                (x1 as u32 / k).min(s - 1),
                y0 as u32 / k,
                (y1 as u32 / k).min(s - 1),
            );
            (ty0..=ty1).any(|y| (tx0..=tx1).any(|x| tex[(y * s + x) as usize] > near_z))
        })
        .collect()
}

/// How a representation's picture differs from the full plant's.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fidelity {
    /// Soft coverage IoU (sum of min over sum of max).
    pub iou: f64,
    /// The representation's covered area over the full plant's.
    pub area_ratio: f64,
    /// Mean absolute difference, 8-bit levels, over the three channels of the pixels either covers.
    pub mean_abs: f64,
    /// 99th percentile, over the same pixels, of the largest channel difference.
    pub p99: f64,
}

/// The thresholds of `docs/public/docs/engine-dev/geometry/clade.md` section 1.2 (per camera).
#[derive(Clone, Copy, Debug)]
pub struct Thresholds {
    pub min_iou: f64,
    pub max_mean_abs: f64,
    pub max_p99: f64,
    /// Largest `|area_ratio - 1|`.
    pub max_area_delta: f64,
}

impl Thresholds {
    pub const PLAN: Self = Self {
        min_iou: 0.985,
        max_mean_abs: 2.0,
        max_p99: 24.0,
        max_area_delta: 0.015,
    };

    pub fn passes(&self, f: &Fidelity) -> bool {
        f.iou >= self.min_iou
            && f.mean_abs <= self.max_mean_abs
            && f.p99 <= self.max_p99
            && (f.area_ratio - 1.0).abs() <= self.max_area_delta
    }
}

/// The picture box-filtered by `k` x `k` pixels (coverage and colour over black averaged).
pub fn reduce(img: &Image, k: u32) -> Image {
    if k <= 1 {
        return img.clone();
    }
    let (w, h) = (img.w / k, img.h / k);
    let mut out = Image {
        w,
        h,
        coverage: vec![0.0; (w * h) as usize],
        rgb: vec![[0.0; 3]; (w * h) as usize],
    };
    let n = (k * k) as f32;
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) as usize;
            for sy in 0..k {
                for sx in 0..k {
                    let i = ((y * k + sy) * img.w + x * k + sx) as usize;
                    out.coverage[o] += img.coverage[i] / n;
                    for c in 0..3 {
                        out.rgb[o][c] += img.rgb[i][c] / n;
                    }
                }
            }
        }
    }
    out
}

/// The box filters [`compare_scales`] measures at: the picture as drawn, and 2x2 and 4x4 pixel
/// blocks (detail a viewer cannot resolve at a glance; the parity passes' 8x8 means are coarser).
pub const SCALES: [u32; 3] = [1, 2, 4];

/// The gate's floor rule (`docs/public/docs/engine-dev/geometry/clade.md`, M0): a representation is within the floor when it is no
/// worse than the full plant seen from an eye moved a quarter pixel ([`quarter_pixel_moved`]) on IoU,
/// colour mean and p99, and its area is within [`Thresholds::PLAN`]'s 1.5%.
pub fn within_floor(m: &Fidelity, floor: &Fidelity) -> bool {
    m.iou >= floor.iou
        && m.mean_abs <= floor.mean_abs
        && m.p99 <= floor.p99
        && (m.area_ratio - 1.0).abs() <= Thresholds::PLAN.max_area_delta
}

/// `cam` moved a quarter of a pixel (at `center`'s depth, image height `h`) right and up: the floor's view.
pub fn quarter_pixel_moved(cam: &Camera, center: V3, h: u32) -> Camera {
    let d = ((center[0] - cam.eye[0]).powi(2)
        + (center[1] - cam.eye[1]).powi(2)
        + (center[2] - cam.eye[2]).powi(2))
    .sqrt();
    let q = 0.25 * d / cam.scale(h);
    let f = cam.forward();
    let l = (f[0] * f[0] + f[2] * f[2]).sqrt().max(1e-6);
    let right = [-f[2] / l, 0.0, f[0] / l];
    Camera {
        eye: [
            cam.eye[0] + right[0] * q,
            cam.eye[1] + q,
            cam.eye[2] + right[2] * q,
        ],
        ..*cam
    }
}

/// [`compare`] at each of [`SCALES`].
pub fn compare_scales(rep: &Image, full: &Image) -> [Fidelity; 3] {
    SCALES.map(|k| compare(&reduce(rep, k), &reduce(full, k)))
}

pub fn compare(rep: &Image, full: &Image) -> Fidelity {
    assert_eq!((rep.w, rep.h), (full.w, full.h));
    let (mut inter, mut union, mut a_rep, mut a_full) = (0f64, 0f64, 0f64, 0f64);
    let mut sum = 0f64;
    let mut worst: Vec<f32> = Vec::new();
    for i in 0..rep.coverage.len() {
        let (a, b) = (rep.coverage[i] as f64, full.coverage[i] as f64);
        inter += a.min(b);
        union += a.max(b);
        a_rep += a;
        a_full += b;
        if a > 0.0 || b > 0.0 {
            let d: [f32; 3] = std::array::from_fn(|k| (rep.rgb[i][k] - full.rgb[i][k]).abs());
            sum += (d[0] + d[1] + d[2]) as f64 / 3.0;
            worst.push(d[0].max(d[1]).max(d[2]));
        }
    }
    let p99 = if worst.is_empty() {
        0.0
    } else {
        let k = ((worst.len() - 1) as f64 * 0.99).round() as usize;
        *worst.select_nth_unstable_by(k, f32::total_cmp).1 as f64
    };
    Fidelity {
        iou: inter / union.max(1e-12),
        area_ratio: a_rep / a_full.max(1e-12),
        mean_abs: sum / worst.len().max(1) as f64,
        p99,
    }
}

/// One camera of the harness: a yaw, a pitch and the plant's diameter as a share of the height.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub yaw: f32,
    pub pitch: f32,
    pub diameter_share: f32,
}

/// The plan's cameras: 8 yaws (45 degree steps) times 2 pitches (0 and -30 degrees), at the
/// hand-over and at 50% and 25% of its distance (diameter shares x1, x2, x4).
pub fn plan_views(handover_share: f32) -> Vec<View> {
    let mut v = Vec::new();
    for dist in [1.0f32, 0.5, 0.25] {
        for pitch in [0.0f32, -30.0] {
            for k in 0..8 {
                v.push(View {
                    yaw: (k as f32 * 45.0).to_radians(),
                    pitch: pitch.to_radians(),
                    diameter_share: handover_share / dist,
                });
            }
        }
    }
    v
}

/// How the harness renders: image height, samples a pixel per axis, jittered frames resolved.
#[derive(Clone, Copy, Debug)]
pub struct Resolve {
    pub height: u32,
    pub ss: u32,
    pub frames: u32,
    pub fov_y: f32,
}

impl Resolve {
    /// The plan's 768-pixel image, 2x2 samples, 16 resolved frames, the editor's 45 degrees.
    pub const PLAN: Self = Self {
        height: 768,
        ss: 2,
        frames: 16,
        fov_y: std::f32::consts::FRAC_PI_4,
    };

    pub fn render(&self, plant: &Plant, cam: &Camera, light: &Light) -> Image {
        render_resolved(
            plant,
            cam,
            self.height,
            self.height,
            self.ss,
            self.frames,
            light,
        )
    }

    /// [`render_temporal`] at this resolve.
    pub fn render_temporal(
        &self,
        plant_for: &(dyn Fn(u32) -> Plant + Sync),
        cam: &Camera,
        light: &Light,
    ) -> Temporal {
        render_temporal(
            plant_for,
            cam,
            self.height,
            self.height,
            self.ss,
            self.frames,
            light,
        )
    }
}

/// Renders `rep` and `full` from every view (in parallel over views) and compares them.
pub fn measure(
    rep: &Plant,
    full: &Plant,
    views: &[View],
    res: &Resolve,
    light: &Light,
) -> Vec<(View, [Fidelity; 3])> {
    let (c, r) = full.sphere();
    views
        .par_iter()
        .map(|v| {
            let cam = camera_for(c, r, v.diameter_share, v.yaw, v.pitch, res.fov_y);
            let (a, b) = (res.render(rep, &cam, light), res.render(full, &cam, light));
            (*v, compare_scales(&a, &b))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(size: f32) -> Proto {
        let s = size * 0.5;
        let n = [0.0, 0.0, 1.0];
        let v = |x: f32, y: f32, u: f32, w: f32| Vertex {
            p: [x, y, 0.0],
            n,
            uv: [u, w],
        };
        Proto {
            verts: vec![
                v(-s, -s, 0.0, 1.0),
                v(s, -s, 1.0, 1.0),
                v(s, s, 1.0, 0.0),
                v(-s, s, 0.0, 0.0),
            ],
            tris: vec![[0, 1, 2], [0, 2, 3]],
            tri_material: vec![0, 0],
        }
    }

    fn cam() -> Camera {
        // Looking down -z at the origin from z = 3.
        Camera {
            eye: [0.0, 0.0, 3.0],
            yaw: 0.0,
            pitch: 0.0,
            fov_y: std::f32::consts::FRAC_PI_4,
        }
    }

    #[test]
    fn identical_plants_compare_equal() {
        let p = Plant::single(quad(1.0), vec![Material::default()]);
        let a = render(&p, &cam(), 64, 64, 2, &Light::default());
        let f = compare(&a, &a);
        assert!(a.coverage.iter().any(|&c| c > 0.0));
        assert_eq!(
            (f.iou, f.area_ratio, f.mean_abs, f.p99),
            (1.0, 1.0, 0.0, 0.0)
        );
        assert!(Thresholds::PLAN.passes(&f));
    }

    #[test]
    fn instanced_equals_flattened() {
        // Two placements of one quad against the same triangles written out flat.
        let q = quad(0.5);
        let m0 = [
            [1.0, 0.0, 0.0, -0.4],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let m1 = [
            [0.0, -1.0, 0.0, 0.4],
            [1.0, 0.0, 0.0, 0.1],
            [0.0, 0.0, 1.0, 0.2],
        ];
        let inst = Plant {
            protos: vec![q.clone()],
            placements: vec![Placement { proto: 0, m: m0 }, Placement { proto: 0, m: m1 }],
            materials: vec![Material::default()],
        };
        let mut flat = Proto::default();
        for m in [m0, m1] {
            let base = flat.verts.len() as u32;
            let (nm, sign) = normal_matrix(&m);
            for v in &q.verts {
                let n = std::array::from_fn(|r| {
                    (nm[r][0] * v.n[0] + nm[r][1] * v.n[1] + nm[r][2] * v.n[2]) * sign
                });
                flat.verts.push(Vertex {
                    p: transform_point(&m, v.p),
                    n,
                    uv: v.uv,
                });
            }
            flat.tris.extend(q.tris.iter().map(|t| t.map(|i| i + base)));
            flat.tri_material.extend_from_slice(&q.tri_material);
        }
        let flat = Plant::single(flat, vec![Material::default()]);
        assert_eq!(inst.triangles(), 4);
        assert_eq!(inst.stored_triangles(), 2);
        let (a, b) = (
            render(&inst, &cam(), 96, 96, 2, &Light::default()),
            render(&flat, &cam(), 96, 96, 2, &Light::default()),
        );
        let f = compare(&a, &b);
        assert!(f.iou > 0.9999 && f.mean_abs < 1e-3, "{f:?}");
    }

    #[test]
    fn alpha_test_removes_cut_out_texels() {
        // Left half of the texture transparent: half the quad's area remains.
        let texels = (0..16 * 16)
            .map(|i| {
                if i % 16 < 8 {
                    [1.0, 1.0, 1.0, 0.0]
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                }
            })
            .collect();
        let tex = Texture {
            w: 16,
            h: 16,
            texels,
        };
        let opaque = Plant::single(
            quad(1.0),
            vec![Material {
                albedo: Some(tex.clone()),
                tint: [1.0; 3],
                ..Material::default()
            }],
        );
        let cut = Plant::single(
            quad(1.0),
            vec![Material {
                albedo: Some(tex),
                tint: [1.0; 3],
                alpha_cutoff: Some(0.5),
                ..Material::default()
            }],
        );
        let (a, b) = (
            render(&cut, &cam(), 128, 128, 2, &Light::default()),
            render(&opaque, &cam(), 128, 128, 2, &Light::default()),
        );
        let f = compare(&a, &b);
        assert!((f.area_ratio - 0.5).abs() < 0.03, "{f:?}");
        assert!(!Thresholds::PLAN.passes(&f));
    }

    #[test]
    fn a_shifted_plant_fails_the_gate() {
        let p = Plant::single(quad(1.0), vec![Material::default()]);
        let mut q = p.clone();
        q.placements[0].m[0][3] = 0.05;
        let (a, b) = (
            render(&q, &cam(), 128, 128, 2, &Light::default()),
            render(&p, &cam(), 128, 128, 2, &Light::default()),
        );
        let f = compare(&a, &b);
        assert!(f.iou < 0.95, "{f:?}");
        assert!(!Thresholds::PLAN.passes(&f));
    }

    /// Many small leaves seen small: a quarter-pixel move reads as a different picture unless the
    /// jittered frames are resolved, as the temporal pass does.
    #[test]
    fn resolved_frames_tolerate_a_subpixel_move() {
        let mut seed = 7u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 - 0.5
        };
        let placements = (0..400)
            .map(|_| Placement {
                proto: 0,
                m: [
                    [0.05, 0.0, 0.0, rnd()],
                    [0.0, 0.05, 0.0, rnd()],
                    [0.0, 0.0, 0.05, rnd() * 0.2],
                ],
            })
            .collect();
        let p = Plant {
            protos: vec![quad(1.0)],
            placements,
            materials: vec![Material::default()],
        };
        let base = Camera {
            eye: [0.0, 0.0, 6.0],
            yaw: 0.0,
            pitch: 0.0,
            fov_y: std::f32::consts::FRAC_PI_4,
        };
        let quarter = 0.25 * 6.0 / base.scale(96);
        let moved = Camera {
            eye: [quarter, quarter, 6.0],
            ..base
        };
        let raw = compare(
            &render(&p, &moved, 96, 96, 2, &Light::default()),
            &render(&p, &base, 96, 96, 2, &Light::default()),
        );
        let resolved = compare(
            &render_resolved(&p, &moved, 96, 96, 2, 16, &Light::default()),
            &render_resolved(&p, &base, 96, 96, 2, 16, &Light::default()),
        );
        assert!(
            resolved.iou > raw.iou && resolved.mean_abs < raw.mean_abs,
            "raw {raw:?} resolved {resolved:?}"
        );
    }

    #[test]
    fn reduce_averages_blocks() {
        let img = Image {
            w: 4,
            h: 2,
            coverage: vec![1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            rgb: vec![[8.0, 0.0, 4.0]; 8],
        };
        let r = reduce(&img, 2);
        assert_eq!((r.w, r.h), (2, 1));
        assert_eq!(r.coverage, vec![0.5, 1.0]);
        assert_eq!(r.rgb[0], [8.0, 0.0, 4.0]);
        let big = Image {
            w: 8,
            h: 8,
            coverage: vec![1.0; 64],
            rgb: vec![[3.0, 2.0, 1.0]; 64],
        };
        let s = compare_scales(&big, &big);
        assert!(s.iter().all(|m| m.iou == 1.0 && m.mean_abs == 0.0));
    }

    #[test]
    fn camera_for_frames_the_sphere_at_the_share() {
        // A sphere of radius 1 at diameter share 0.5: its projected diameter is half the height.
        let c = camera_for(
            [0.0, 0.0, 0.0],
            1.0,
            0.5,
            0.3,
            -0.2,
            std::f32::consts::FRAC_PI_4,
        );
        let d = dot(sub([0.0; 3], c.eye), sub([0.0; 3], c.eye)).sqrt();
        let px = 2.0 / d * c.scale(720);
        assert!((px - 360.0).abs() < 0.5, "{px}");
    }

    /// A small quad behind a large one is culled; one beside it is kept.
    #[test]
    fn occlusion_culls_what_is_behind() {
        let big = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let behind = [
            [0.2, 0.0, 0.0, 0.0],
            [0.0, 0.2, 0.0, 0.0],
            [0.0, 0.0, 0.2, -1.0],
        ];
        let beside = [
            [0.2, 0.0, 0.0, 1.2],
            [0.0, 0.2, 0.0, 0.0],
            [0.0, 0.0, 0.2, -1.0],
        ];
        let p = Plant {
            protos: vec![quad(1.0)],
            placements: [big, behind, beside]
                .iter()
                .map(|&m| Placement { proto: 0, m })
                .collect(),
            materials: vec![Material::default()],
        };
        assert_eq!(
            occlusion_survivors(&p, &cam(), 128),
            vec![true, false, true]
        );
    }

    #[test]
    fn plan_views_are_the_plans_48() {
        let v = plan_views(0.25);
        assert_eq!(v.len(), 48);
        assert!(v.iter().any(|v| (v.diameter_share - 1.0).abs() < 1e-6));
    }
}
