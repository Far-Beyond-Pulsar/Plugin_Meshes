//! Shape fidelity of virtual geometry against the classic rendering of the same mesh.
//!
//! 1. `ab_images` (ignored, needs frames): compares the frames an engine run wrote for one
//!    mesh with virtual geometry on (`<case>_vg__<camera>__<lit|albedo|normal>.png`), off
//!    (`<case>_cl__...`) and without the mesh (`<case>_bg__...`): silhouette IoU and area ratio,
//!    colour difference, world-normal angle difference, the worst 64 px window, and one review
//!    sheet per case. `VGFIX_DIR` is the folder with the frames, `VGFIX_SHEETS` where the sheets
//!    go, `VGFIX_CASES` a comma separated list (default: every case found).
//! 2. CPU tests of the simplifier on synthetic shapes (a box with a hole, a thin plate, a fan of
//!    cut-out leaf cards): the cut at every distance keeps the silhouette and the volume.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use image::{imageops, GrayImage, RgbImage};

fn dir(var: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(var).unwrap_or_else(|| panic!("{var} not set")))
}

fn frame(root: &Path, tag: &str, cam: &str, kind: &str) -> Option<RgbImage> {
    image::open(root.join(format!("{tag}__{cam}__{kind}.png"))).ok().map(|i| i.to_rgb8())
}

/// Pixels of `with` that differ from the empty frame by more than a few levels.
fn mask(with: &RgbImage, bg: &RgbImage) -> Vec<bool> {
    with.pixels()
        .zip(bg.pixels())
        .map(|(a, b)| (0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap() > 10)
        .collect()
}

fn luma(p: &image::Rgb<u8>) -> f32 {
    0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32
}

fn decode_normal(p: &image::Rgb<u8>) -> [f32; 3] {
    let v = [p[0] as f32 / 127.5 - 1.0, p[1] as f32 / 127.5 - 1.0, p[2] as f32 / 127.5 - 1.0];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / l, v[1] / l, v[2] / l]
}

#[derive(Default)]
struct Metrics {
    iou: f64,
    area_ratio: f64,
    albedo_mean: f64,
    albedo_over32: f64,
    lit_mean: f64,
    normal_mean_deg: f64,
    normal_p95_deg: f64,
    worst: (u32, u32, f64),
}

fn metrics(vg: &[RgbImage; 3], cl: &[RgbImage; 3], bg: &RgbImage) -> Metrics {
    let (w, h) = vg[0].dimensions();
    let (mv, mc) = (mask(&vg[1], bg), mask(&cl[1], bg));
    let (mut inter, mut uni, mut av, mut ac) = (0usize, 0usize, 0usize, 0usize);
    let (mut asum, mut aover, mut lsum) = (0f64, 0usize, 0f64);
    let mut angles = Vec::new();
    let mut diff_map = vec![0f32; (w * h) as usize];
    for i in 0..(w * h) as usize {
        let (a, b) = (mv[i], mc[i]);
        av += a as usize;
        ac += b as usize;
        inter += (a && b) as usize;
        uni += (a || b) as usize;
        if !(a || b) {
            continue;
        }
        let (x, y) = (i as u32 % w, i as u32 / w);
        let da = (0..3).map(|k| vg[1].get_pixel(x, y)[k].abs_diff(cl[1].get_pixel(x, y)[k])).max().unwrap() as f64;
        asum += da;
        aover += (da > 32.0) as usize;
        let dl = (luma(vg[0].get_pixel(x, y)) - luma(cl[0].get_pixel(x, y))).abs() as f64;
        lsum += dl;
        diff_map[i] = dl as f32;
        if a && b {
            let (n0, n1) = (decode_normal(vg[2].get_pixel(x, y)), decode_normal(cl[2].get_pixel(x, y)));
            let d = (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).clamp(-1.0, 1.0);
            angles.push(d.acos().to_degrees());
        }
    }
    angles.sort_by(f32::total_cmp);
    let mut m = Metrics {
        iou: inter as f64 / uni.max(1) as f64,
        area_ratio: av as f64 / ac.max(1) as f64,
        albedo_mean: asum / uni.max(1) as f64,
        albedo_over32: aover as f64 / uni.max(1) as f64,
        lit_mean: lsum / uni.max(1) as f64,
        normal_mean_deg: angles.iter().map(|&a| a as f64).sum::<f64>() / angles.len().max(1) as f64,
        normal_p95_deg: angles.get(angles.len() * 95 / 100).copied().unwrap_or(0.0) as f64,
        worst: (0, 0, 0.0),
    };
    // Worst 64 px window by summed luma difference (stride 16).
    let win = 64u32;
    let mut y = 0;
    while y + win <= h {
        let mut x = 0;
        while x + win <= w {
            let mut s = 0f64;
            for yy in (y..y + win).step_by(2) {
                for xx in (x..x + win).step_by(2) {
                    s += diff_map[(yy * w + xx) as usize] as f64;
                }
            }
            if s > m.worst.2 {
                m.worst = (x, y, s);
            }
            x += 16;
        }
        y += 16;
    }
    m
}

fn diff_image(a: &RgbImage, b: &RgbImage) -> RgbImage {
    let (w, h) = a.dimensions();
    RgbImage::from_fn(w, h, |x, y| {
        let (p, q) = (a.get_pixel(x, y), b.get_pixel(x, y));
        let s = (luma(p) - luma(q)) * 4.0;
        let base = (luma(q) * 0.25) as u8;
        image::Rgb([base.saturating_add(s.max(0.0).min(255.0) as u8), base, base.saturating_add((-s).max(0.0).min(255.0) as u8)])
    })
}

fn crop4(img: &RgbImage, x: u32, y: u32) -> RgbImage {
    let c = imageops::crop_imm(img, x, y, 64, 64).to_image();
    imageops::resize(&c, 256, 256, imageops::FilterType::Nearest)
}

/// Crop to the covered area of `full` (plus a margin) and enlarge (nearest) to about 360 px tall,
/// so far cameras are legible on a sheet. Returns the crop rectangle.
fn focus_rect(full: &Shot) -> (u32, u32, u32, u32) {
    let (mut x0, mut y0, mut x1, mut y1) = (full.w, full.h, 0, 0);
    for y in 0..full.h {
        for x in 0..full.w {
            if full.cov[(y * full.w + x) as usize] > 0.01 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x1 < x0 {
        return (0, 0, full.w, full.h);
    }
    let m = ((x1 - x0).max(y1 - y0) / 8).max(4);
    let (x0, y0) = (x0.saturating_sub(m), y0.saturating_sub(m));
    let (x1, y1) = ((x1 + m).min(full.w - 1), (y1 + m).min(full.h - 1));
    (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
}

fn focus(img: &RgbImage, r: (u32, u32, u32, u32)) -> RgbImage {
    let c = imageops::crop_imm(img, r.0, r.1, r.2, r.3).to_image();
    let k = (360 / r.3.max(1)).clamp(1, 12);
    imageops::resize(&c, c.width() * k, c.height() * k, imageops::FilterType::Nearest)
}

fn hstack(tiles: &[RgbImage]) -> RgbImage {
    let h = tiles.iter().map(|t| t.height()).max().unwrap();
    let w: u32 = tiles.iter().map(|t| t.width()).sum();
    let mut out = RgbImage::new(w, h);
    let mut x = 0;
    for t in tiles {
        imageops::replace(&mut out, t, x as i64, 0);
        x += t.width();
    }
    out
}

fn vstack(tiles: &[RgbImage]) -> RgbImage {
    let w = tiles.iter().map(|t| t.width()).max().unwrap();
    let h: u32 = tiles.iter().map(|t| t.height()).sum();
    let mut out = RgbImage::new(w, h);
    let mut y = 0;
    for t in tiles {
        imageops::replace(&mut out, t, 0, y as i64);
        y += t.height();
    }
    out
}

fn small(img: &RgbImage, w: u32) -> RgbImage {
    let h = img.height() * w / img.width();
    imageops::resize(img, w, h, imageops::FilterType::Triangle)
}

#[test]
#[ignore = "needs frames written by the engine harness (VGFIX_DIR)"]
fn ab_images() {
    let root = dir("VGFIX_DIR");
    let sheets = dir("VGFIX_SHEETS");
    std::fs::create_dir_all(&sheets).unwrap();
    let only: Option<Vec<String>> = std::env::var("VGFIX_CASES").ok().map(|v| v.split(',').map(str::to_owned).collect());
    let mut cases: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.split_once("_vg__").map(|(c, _)| c.to_owned()))
        .collect();
    cases.sort();
    cases.dedup();
    let cams = ["near_a", "near_b", "mid_a", "mid_b", "far_a", "vfar_a"];
    for case in cases {
        if only.as_ref().is_some_and(|o| !o.contains(&case)) {
            continue;
        }
        let mut rows = Vec::new();
        for cam in cams {
            let load = |tag: &str| -> Option<[RgbImage; 3]> {
                Some([frame(&root, &format!("{case}_{tag}"), cam, "lit")?, frame(&root, &format!("{case}_{tag}"), cam, "albedo")?, frame(&root, &format!("{case}_{tag}"), cam, "normal")?])
            };
            let (Some(vg), Some(cl), Some(bg)) = (load("vg"), load("cl"), frame(&root, &format!("{case}_bg"), cam, "albedo")) else { continue };
            let m = metrics(&vg, &cl, &bg);
            println!(
                "VGFIXM {case} {cam}: iou {:.4} area_vg/cl {:.4} albedo_mean {:.2} albedo>32 {:.2}% lit_mean {:.2} normal_mean {:.2}deg p95 {:.1}deg worst@({},{})",
                m.iou, m.area_ratio, m.albedo_mean, m.albedo_over32 * 100.0, m.lit_mean, m.normal_mean_deg, m.normal_p95_deg, m.worst.0, m.worst.1
            );
            let (wx, wy, _) = m.worst;
            let crop = hstack(&[crop4(&vg[0], wx, wy), crop4(&cl[0], wx, wy), crop4(&diff_image(&vg[0], &cl[0]), wx, wy)]);
            crop.save(sheets.join(format!("{case}_{cam}_worst_VG-left_classic-mid_diff-right.png"))).unwrap();
            let cell = 300;
            rows.push(hstack(&[small(&vg[0], cell), small(&cl[0], cell), small(&diff_image(&vg[0], &cl[0]), cell), small(&vg[2], cell), small(&cl[2], cell), small(&crop, cell)]));
        }
        if !rows.is_empty() {
            let sheet = vstack(&rows);
            sheet.save(sheets.join(format!("{case}_sheet_cols_VGlit_classiclit_diff_VGnormal_classicnormal_worstcrop.png"))).unwrap();
        }
    }
    let _ = GrayImage::new(1, 1);
}

// ── CPU A/B: the cut of the cluster DAG against the full mesh ────────────────────────────────

use helio_vg_build::*;
use helio_vg_format::{attr_record, VertexAttr};
use rayon::prelude::*;

pub struct RawMesh {
    pub positions: Vec<[f32; 3]>,
    pub attributes: Vec<u8>,
    pub indices: Vec<u32>,
    pub tri_material: Vec<u32>,
}

/// Reads a native `.mesh` (any version): 40 byte vertices and `u32` indices; v3+ carry the
/// sections as JSON after the geometry.
pub fn read_mesh(path: &Path) -> RawMesh {
    let b = std::fs::read(path).unwrap();
    assert_eq!(&b[0..4], b"PMSH");
    let ver = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let vc = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    let ic = u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
    let (hs, mlen) = match ver {
        1 => (24, 0),
        2 => (40, 0),
        3 => (48, u64::from_le_bytes(b[40..48].try_into().unwrap()) as usize),
        4 => (56, u64::from_le_bytes(b[40..48].try_into().unwrap()) as usize),
        5 => (81, u64::from_le_bytes(b[40..48].try_into().unwrap()) as usize),
        _ => panic!("version {ver}"),
    };
    let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let mut positions = Vec::with_capacity(vc);
    let mut attributes = Vec::with_capacity(vc * helio_vg_format::ATTR_STRIDE as usize);
    for k in 0..vc {
        let o = hs + k * 40;
        positions.push([f(o), f(o + 4), f(o + 8)]);
        attributes.extend_from_slice(&attr_record(u(o + 32), u(o + 36), f(o + 12), [f(o + 16), f(o + 20)], [f(o + 24), f(o + 28)]));
    }
    let istart = hs + vc * 40;
    let indices: Vec<u32> = (0..ic).map(|k| u(istart + k * 4)).collect();
    let mut tri_material = Vec::new();
    if mlen > 0 {
        let meta: serde_json::Value = serde_json::from_slice(&b[istart + ic * 4..istart + ic * 4 + mlen]).unwrap();
        if let Some(sections) = meta[0].as_array() {
            tri_material = vec![0u32; ic / 3];
            for (s, sec) in sections.iter().enumerate() {
                let first = sec["first_index"].as_u64().unwrap() as usize / 3;
                let n = sec["index_count"].as_u64().unwrap() as usize / 3;
                for t in tri_material.iter_mut().skip(first).take(n) {
                    *t = s as u32;
                }
            }
        }
    }
    RawMesh { positions, attributes, indices, tri_material }
}

impl RawMesh {
    pub fn input(&self) -> MeshInput<'_> {
        MeshInput {
            positions: &self.positions,
            attributes: &self.attributes,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            indices: &self.indices[..self.indices.len() / 3 * 3],
            tri_material: &self.tri_material,
        }
    }
    pub fn bounds(&self) -> ([f32; 3], f32) {
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &self.positions {
            for a in 0..3 {
                mn[a] = mn[a].min(p[a]);
                mx[a] = mx[a].max(p[a]);
            }
        }
        let c = [(mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, (mn[2] + mx[2]) / 2.0];
        let r = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2)).sqrt() / 2.0;
        (c, r)
    }
}

type V3 = [f32; 3];
#[derive(Clone, Copy)]
pub struct Vert {
    pub p: V3,
    pub n: V3,
}

fn sub3(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot3(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross3(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn norm3(a: V3) -> V3 { let l = dot3(a, a).sqrt().max(1e-12); [a[0] / l, a[1] / l, a[2] / l] }

pub const FOV_Y: f32 = std::f32::consts::FRAC_PI_3;

/// Camera of the engine harness (`direction(yaw, pitch)`, vertical field of view 60 degrees).
#[derive(Clone, Copy)]
pub struct Cam {
    pub p: V3,
    pub yaw: f32,
    pub pitch: f32,
}
impl Cam {
    pub fn forward(&self) -> V3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [sy * cp, sp, -cy * cp]
    }
    pub fn scale(&self, h: u32) -> f32 { h as f32 / (2.0 * (FOV_Y * 0.5).tan()) }
}

pub struct Shot {
    pub w: u32,
    pub h: u32,
    pub cov: Vec<f32>,
    pub depth: Vec<f32>,
    pub nrm: Vec<V3>,
}

/// Rasterises with `ss` x `ss` samples per pixel: coverage, mean depth and mean interpolated
/// normal (facing the camera) of the covered samples.
pub fn raster(tris: &[[Vert; 3]], cam: &Cam, w: u32, h: u32, ss: u32) -> Shot {
    let (sw, sh) = (w * ss, h * ss);
    let f = cam.forward();
    let right = norm3(cross3(f, [0.0, 1.0, 0.0]));
    let up = cross3(right, f);
    let scale = cam.scale(sh);
    let mut depth = vec![f32::INFINITY; (sw * sh) as usize];
    let mut nrm = vec![[0f32; 3]; (sw * sh) as usize];
    for t in tris {
        let mut s = [[0f32; 3]; 3];
        let mut ok = true;
        for k in 0..3 {
            let d = sub3(t[k].p, cam.p);
            let z = dot3(d, f);
            if z < 0.05 { ok = false; break; }
            s[k] = [sw as f32 * 0.5 + dot3(d, right) / z * scale, sh as f32 * 0.5 - dot3(d, up) / z * scale, z];
        }
        if !ok { continue; }
        let area = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[1][1] - s[0][1]) * (s[2][0] - s[0][0]);
        if area.abs() < 1e-9 { continue; }
        let x0 = s.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
        let x1 = s.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max).ceil().min(sw as f32) as i32;
        let y0 = s.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
        let y1 = s.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil().min(sh as f32) as i32;
        let fnorm = cross3(sub3(t[1].p, t[0].p), sub3(t[2].p, t[0].p));
        for y in y0..y1 {
            for x in x0..x1 {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((s[1][0] - px) * (s[2][1] - py) - (s[1][1] - py) * (s[2][0] - px)) / area;
                let w1 = ((s[2][0] - px) * (s[0][1] - py) - (s[2][1] - py) * (s[0][0] - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 { continue; }
                let iz = w0 / s[0][2] + w1 / s[1][2] + w2 / s[2][2];
                let z = 1.0 / iz;
                let i = (y as u32 * sw + x as u32) as usize;
                if z < depth[i] {
                    depth[i] = z;
                    let mut n = [
                        t[0].n[0] * w0 + t[1].n[0] * w1 + t[2].n[0] * w2,
                        t[0].n[1] * w0 + t[1].n[1] * w1 + t[2].n[1] * w2,
                        t[0].n[2] * w0 + t[1].n[2] * w1 + t[2].n[2] * w2,
                    ];
                    if dot3(n, n) < 1e-8 { n = fnorm; }
                    n = norm3(n);
                    // Two-sided shading: the normal faces the viewer.
                    if dot3(n, f) > 0.0 { n = [-n[0], -n[1], -n[2]]; }
                    nrm[i] = n;
                }
            }
        }
    }
    let mut cov = vec![0f32; (w * h) as usize];
    let mut dd = vec![f32::INFINITY; (w * h) as usize];
    let mut nn = vec![[0f32; 3]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let (mut hit, mut dsum, mut nsum) = (0u32, 0f32, [0f32; 3]);
            for sy in 0..ss {
                for sx in 0..ss {
                    let i = ((y * ss + sy) * sw + x * ss + sx) as usize;
                    if depth[i].is_finite() {
                        hit += 1;
                        dsum += depth[i];
                        for a in 0..3 { nsum[a] += nrm[i][a]; }
                    }
                }
            }
            let o = (y * w + x) as usize;
            cov[o] = hit as f32 / (ss * ss) as f32;
            if hit > 0 {
                dd[o] = dsum / hit as f32;
                nn[o] = norm3(nsum);
            }
        }
    }
    Shot { w, h, cov, depth: dd, nrm: nn }
}

pub fn full_tris(m: &RawMesh) -> Vec<[Vert; 3]> {
    let vert = |i: u32| {
        let a = VertexAttr::decode(&m.attributes[i as usize * helio_vg_format::ATTR_STRIDE as usize..]).unwrap();
        Vert { p: m.positions[i as usize], n: a.normal }
    };
    m.indices.chunks_exact(3).map(|t| [vert(t[0]), vert(t[1]), vert(t[2])]).collect()
}

pub fn cut_tris(r: &VgeoReader, sel: &[SelectedCluster]) -> Vec<[Vert; 3]> {
    let mut out = Vec::new();
    for s in sel {
        let d = r.decode(s).unwrap();
        let stride = helio_vg_format::ATTR_STRIDE as usize;
        let vert = |i: u8| {
            let a = VertexAttr::decode(&d.attributes[i as usize * stride..]).unwrap();
            Vert { p: d.positions[i as usize], n: a.normal }
        };
        for t in &d.tris {
            out.push([vert(t[0]), vert(t[1]), vert(t[2])]);
        }
    }
    out
}

/// Heat ramp (dark blue, cyan, green, yellow, red) of `t` in 0..1.
fn ramp(t: f32) -> V3 {
    let t = t.clamp(0.0, 1.0) * 4.0;
    let (i, f) = (t.floor().min(3.0) as usize, t - t.floor().min(3.0));
    let stops: [V3; 5] = [[0.05, 0.05, 0.5], [0.0, 0.8, 0.9], [0.1, 0.8, 0.2], [0.95, 0.9, 0.1], [0.9, 0.1, 0.1]];
    [0, 1, 2].map(|k| stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f)
}

/// The cut with every triangle given a debug colour (carried in the normal slot, 0..1 mapped to -1..1).
fn cut_tris_colored(r: &VgeoReader, sel: &[SelectedCluster], colour: &dyn Fn(&SelectedCluster, [V3; 3]) -> V3) -> Vec<[Vert; 3]> {
    let mut out = Vec::new();
    for s in sel {
        let d = r.decode(s).unwrap();
        for t in &d.tris {
            let p = [0, 1, 2].map(|k| d.positions[t[k] as usize]);
            let c = colour(s, p);
            let n = [c[0] * 2.0 - 1.0, c[1] * 2.0 - 1.0, c[2] * 2.0 - 1.0];
            out.push(p.map(|p| Vert { p, n }));
        }
    }
    out
}

/// Labelled debug sheets of one camera: cluster colouring, cut error (pixels, log), triangle size
/// (pixels, log; green is about one pixel), and the difference to the full mesh (coverage in red,
/// normal angle in yellow).
#[allow(clippy::too_many_arguments)]
fn debug_sheets(name: &str, cam_name: &str, r: &VgeoReader, sel: &[SelectedCluster], cam: &Cam, (w, h): (u32, u32), a: &Shot, b: &Shot, out: &Path) {
    let scale = cam.scale(h);
    let dist = |p: V3| dot3(sub3(p, cam.p), sub3(p, cam.p)).sqrt().max(1e-6);
    let hash = |i: u32| {
        let x = i.wrapping_mul(2654435761);
        [((x >> 8) & 255) as f32 / 255.0 * 0.8 + 0.1, ((x >> 16) & 255) as f32 / 255.0 * 0.8 + 0.1, ((x >> 24) & 255) as f32 / 255.0 * 0.8 + 0.1]
    };
    let clusters = cut_tris_colored(r, sel, &|s, _| hash(s.page_id.wrapping_mul(7919) ^ s.cluster_index));
    let error = cut_tris_colored(r, sel, &|s, _| {
        let px = s.cluster.self_error * scale / dist([s.cluster.sphere[0], s.cluster.sphere[1], s.cluster.sphere[2]]);
        ramp((px.max(1e-4).log2() + 6.0) / 8.0)
    });
    let size = cut_tris_colored(r, sel, &|_, p| {
        let e1 = sub3(p[1], p[0]);
        let e2 = sub3(p[2], p[0]);
        let c = cross3(e1, e2);
        let area = 0.5 * dot3(c, c).sqrt();
        let d = dist([(p[0][0] + p[1][0] + p[2][0]) / 3.0, (p[0][1] + p[1][1] + p[2][1]) / 3.0, (p[0][2] + p[1][2] + p[2][2]) / 3.0]);
        let px = area * scale * scale / (d * d);
        ramp((px.max(1e-4).log2() + 6.0) / 10.0)
    });
    let shade = |tris: &[[Vert; 3]]| shot_image(&raster(tris, cam, w, h, 2));
    let diff = RgbImage::from_fn(w, h, |x, y| {
        let i = (y * w + x) as usize;
        let dc = (a.cov[i] - b.cov[i]).abs();
        let both = a.cov[i] > 0.5 && b.cov[i] > 0.5;
        let ang = if both { dot3(a.nrm[i], b.nrm[i]).clamp(-1.0, 1.0).acos().to_degrees() } else { 0.0 };
        let (rr, gg) = ((dc * 255.0) as u8, ((ang / 30.0).min(1.0) * 255.0) as u8);
        image::Rgb([rr.max(gg), gg, if both { 40 } else { 0 }])
    });
    let fr = focus_rect(b);
    let sheet = hstack(&[focus(&shade(&clusters), fr), focus(&shade(&error), fr), focus(&shade(&size), fr), focus(&diff, fr)]);
    sheet.save(out.join(format!("{name}_{cam_name}_debug_clusters-error-trisize-diff.png"))).unwrap();
}

pub struct ShotDiff {
    pub iou: f64,
    pub area_ratio: f64,
    pub depth_rms_rel: f64,
    pub normal_mean_deg: f64,
    pub normal_p95_deg: f64,
}

/// `radius`: the mesh's bounding radius (depth differences are reported relative to it).
pub fn compare_shots(cut: &Shot, full: &Shot, radius: f32) -> ShotDiff {
    let (mut inter, mut uni, mut ac, mut af) = (0f64, 0f64, 0f64, 0f64);
    let (mut dsum, mut dn) = (0f64, 0usize);
    let mut angles = Vec::new();
    for i in 0..cut.cov.len() {
        let (a, b) = (cut.cov[i] as f64, full.cov[i] as f64);
        inter += a.min(b);
        uni += a.max(b);
        ac += a;
        af += b;
        if cut.cov[i] > 0.5 && full.cov[i] > 0.5 {
            let d = (cut.depth[i] - full.depth[i]) as f64;
            dsum += d * d;
            dn += 1;
            let c = dot3(cut.nrm[i], full.nrm[i]).clamp(-1.0, 1.0);
            angles.push(c.acos().to_degrees());
        }
    }
    angles.sort_by(f32::total_cmp);
    ShotDiff {
        iou: inter / uni.max(1e-9),
        area_ratio: ac / af.max(1e-9),
        depth_rms_rel: (dsum / dn.max(1) as f64).sqrt() / radius as f64,
        normal_mean_deg: angles.iter().map(|&a| a as f64).sum::<f64>() / angles.len().max(1) as f64,
        normal_p95_deg: angles.get(angles.len() * 95 / 100).copied().unwrap_or(0.0) as f64,
    }
}

pub fn shot_image(s: &Shot) -> RgbImage {
    RgbImage::from_fn(s.w, s.h, |x, y| {
        let i = (y * s.w + x) as usize;
        let c = s.cov[i];
        let n = s.nrm[i];
        let bg = 24.0;
        let v = |k: f32| (((k * 0.5 + 0.5) * 255.0) * c + bg * (1.0 - c)) as u8;
        image::Rgb([v(n[0]), v(n[1]), v(n[2])])
    })
}

/// The cameras of the engine harness: (name, fraction of the screen height the bounding sphere
/// covers, yaw, pitch).
pub const CAMS: [(&str, f32, f32, f32); 6] = [
    ("near_a", 0.9, 0.5, -0.15),
    ("near_b", 0.9, 2.3, -0.1),
    ("mid_a", 0.3, 0.5, -0.15),
    ("mid_b", 0.3, -0.9, 0.0),
    ("far_a", 0.08, 0.5, -0.15),
    ("vfar_a", 0.025, 0.5, -0.15),
];

pub fn cam_for(center: V3, radius: f32, frac: f32, yaw: f32, pitch: f32) -> Cam {
    let d = radius / (frac * (FOV_Y * 0.5).tan());
    let c = Cam { p: [0.0; 3], yaw, pitch };
    let f = c.forward();
    Cam { p: [center[0] - f[0] * d, center[1] - f[1] * d, center[2] - f[2] * d], yaw, pitch }
}

/// Builds `mesh`, then for every camera compares the cut (tau 1 px at `height`) with the full mesh.
pub fn cpu_ab(name: &str, mesh: &RawMesh, height: u32, out: Option<&Path>) -> Vec<(String, usize, ShotDiff)> {
    let started = std::time::Instant::now();
    // VGFIX_KEEP_COVER: as with the project setting Keep Thin Shapes.
    let keep = std::env::var_os("VGFIX_KEEP_COVER").is_some();
    let options = BuildOptions { content_id: [1, 2], resident_levels: 2 };
    let bytes = build_vgeo_observed(&mesh.input(), None, &options, keep, &mut |_| {}).unwrap();
    let r = VgeoReader::parse(&bytes).unwrap();
    let (c, rad) = mesh.bounds();
    let full = full_tris(mesh);
    println!("CPUAB {name}: {} tris, built {} KiB in {:.1} s", full.len(), bytes.len() / 1024, started.elapsed().as_secs_f32());
    let w = height * 4 / 3;
    let mut rows = Vec::new();
    for (cam_name, frac, yaw, pitch) in CAMS {
        let cam = cam_for(c, rad, frac, yaw, pitch);
        let sel = r
            .select_clusters(1.0, &Projection { eye: cam.p, scale: cam.scale(height) })
            .unwrap();
        let tris = cut_tris(&r, &sel);
        let (a, b) = rayon::join(|| raster(&tris, &cam, w, height, 2), || raster(&full, &cam, w, height, 2));
        let d = compare_shots(&a, &b, rad);
        println!(
            "CPUAB {name} {cam_name}: cut {} of {} tris | iou {:.4} area {:.4} depth_rms {:.5}r normal mean {:.2} p95 {:.1} deg",
            tris.len(), full.len(), d.iou, d.area_ratio, d.depth_rms_rel, d.normal_mean_deg, d.normal_p95_deg
        );
        if let Some(out) = out {
            let fr = focus_rect(&b);
            let img = hstack(&[focus(&shot_image(&a), fr), focus(&shot_image(&b), fr)]);
            img.save(out.join(format!("{name}_{cam_name}_cut-left_full-right.png"))).unwrap();
            debug_sheets(name, cam_name, &r, &sel, &cam, (w, height), &a, &b, out);
        }
        rows.push((cam_name.to_string(), tris.len(), d));
    }
    rows
}

#[test]
#[ignore = "diagnostic: VGFIX_MESHES=name=path;name=path (native .mesh), VGFIX_CPU_OUT=<dir>"]
fn cpu_ab_real_meshes() {
    let list = std::env::var("VGFIX_MESHES").expect("VGFIX_MESHES");
    let out = std::env::var_os("VGFIX_CPU_OUT").map(PathBuf::from);
    if let Some(o) = &out {
        std::fs::create_dir_all(o).unwrap();
    }
    for item in list.split(';').filter(|s| !s.is_empty()) {
        let (name, path) = item.split_once('=').unwrap();
        let mesh = read_mesh(Path::new(path));
        cpu_ab(name, &mesh, 768, out.as_deref());
    }
}

/// Per DAG level: groups, triangles produced, and the stored error (median, max) in units of
/// the mesh's bounding radius and in projected pixels at 1/20 of the screen height.
#[test]
#[ignore = "diagnostic: VGFIX_MESHES"]
fn dag_levels() {
    let list = std::env::var("VGFIX_MESHES").expect("VGFIX_MESHES");
    for item in list.split(';').filter(|s| !s.is_empty()) {
        let (name, path) = item.split_once('=').unwrap();
        let mesh = read_mesh(Path::new(path));
        let (_, rad) = mesh.bounds();
        let dag = build_dag(&mesh.input()).unwrap();
        let mut levels: std::collections::BTreeMap<u32, Vec<(f32, usize, f32)>> = Default::default();
        for g in &dag.groups {
            if g.is_root {
                continue;
            }
            let tris: usize = g.produced.iter().map(|&c| dag.clusters[c as usize].tris.len()).sum();
            levels.entry(g.level).or_default().push((g.error, tris, g.sphere[3]));
        }
        println!("DAGLV {name}: radius {rad:.3} source tris {}", dag.source_tris);
        for (level, mut v) in levels {
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            let tris: usize = v.iter().map(|x| x.1).sum();
            let med = v[v.len() / 2].0;
            let max = v.last().unwrap().0;
            let mean_sph = v.iter().map(|x| x.2).sum::<f32>() / v.len() as f32;
            println!(
                "DAGLV {name} level {level}: groups {} tris {tris} error median {:.5}r max {:.5}r | group sphere radius mean {:.4}r",
                v.len(), med / rad, max / rad, mean_sph / rad
            );
        }
    }
}

// ── synthetic shapes ─────────────────────────────────────────────────────────────────────────

fn snorm_pack(n: V3) -> u32 {
    let c = |x: f32| ((x * 127.0).round().clamp(-127.0, 127.0) as i8) as u8 as u32;
    c(n[0]) | (c(n[1]) << 8) | (c(n[2]) << 16)
}

/// Builds meshes from flat tessellated faces (one normal per face, so edges between faces
/// are hard: every face owns its vertices, positions are welded by the builder).
#[derive(Default)]
pub struct Shape {
    pub mesh: Option<RawMesh>,
    positions: Vec<V3>,
    normals: Vec<V3>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl Shape {
    /// Parallelogram `o + s a + t b` (`s`, `t` in 0..1), `n` x `m` cells; the normal is
    /// `a x b`, flipped when `flip`.
    pub fn face(&mut self, o: V3, a: V3, b: V3, n: u32, m: u32, flip: bool) {
        let nr = norm3(cross3(a, b));
        let nr = if flip { [-nr[0], -nr[1], -nr[2]] } else { nr };
        let base = self.positions.len() as u32;
        let la = dot3(a, a).sqrt();
        let lb = dot3(b, b).sqrt();
        for j in 0..=m {
            for i in 0..=n {
                let (s, t) = (i as f32 / n as f32, j as f32 / m as f32);
                self.positions.push([o[0] + a[0] * s + b[0] * t, o[1] + a[1] * s + b[1] * t, o[2] + a[2] * s + b[2] * t]);
                self.normals.push(nr);
                self.uvs.push([s * la, t * lb]);
            }
        }
        for j in 0..m {
            for i in 0..n {
                let k = base + j * (n + 1) + i;
                let q = [k, k + 1, k + n + 2, k + n + 1];
                if !flip {
                    self.indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
                } else {
                    self.indices.extend([q[0], q[2], q[1], q[0], q[3], q[2]]);
                }
            }
        }
    }
    pub fn box_(&mut self, min: V3, max: V3, res: u32) {
        let d = sub3(max, min);
        let (x0, y0, z0, x1, y1, z1) = (min[0], min[1], min[2], max[0], max[1], max[2]);
        self.face([x0, y0, z1], [d[0], 0.0, 0.0], [0.0, d[1], 0.0], res, res, false);
        self.face([x1, y0, z0], [-d[0], 0.0, 0.0], [0.0, d[1], 0.0], res, res, false);
        self.face([x1, y0, z1], [0.0, 0.0, -d[2]], [0.0, d[1], 0.0], res, res, false);
        self.face([x0, y0, z0], [0.0, 0.0, d[2]], [0.0, d[1], 0.0], res, res, false);
        self.face([x0, y1, z1], [d[0], 0.0, 0.0], [0.0, 0.0, -d[2]], res, res, false);
        self.face([x0, y0, z0], [d[0], 0.0, 0.0], [0.0, 0.0, d[2]], res, res, false);
    }
    pub fn finish(self) -> RawMesh {
        let mut attributes = Vec::new();
        for i in 0..self.positions.len() {
            let n = self.normals[i];
            attributes.extend_from_slice(&attr_record(snorm_pack(n), snorm_pack([1.0, 0.0, 0.0]), 1.0, self.uvs[i], [0.0, 0.0]));
        }
        RawMesh { positions: self.positions, attributes, indices: self.indices, tri_material: Vec::new() }
    }
}

/// A slab with a rectangular hole through it: four boxes around the hole (each with all faces,
/// like a modular kit), so the hole's reveals are real walls.
pub fn holed_box(res: u32) -> RawMesh {
    let mut s = Shape::default();
    let (t, h) = (0.5, 0.2);
    s.box_([-1.0, -1.0, -t], [1.0, -h, t], res);
    s.box_([-1.0, h, -t], [1.0, 1.0, t], res);
    s.box_([-1.0, -h, -t], [-h, h, t], res);
    s.box_([h, -h, -t], [1.0, h, t], res);
    s.finish()
}

/// A thin plate (two skins `thickness` apart) with a window hole.
pub fn thin_plate(res: u32, thickness: f32) -> RawMesh {
    let mut s = Shape::default();
    let z = thickness / 2.0;
    let (hx, hy) = (0.3, 0.3);
    let rects = [(-1.0f32, -1.0f32, 1.0f32, -hy), (-1.0, hy, 1.0, 1.0), (-1.0, -hy, -hx, hy), (hx, -hy, 1.0, hy)];
    for (x0, y0, x1, y1) in rects {
        let (n, m) = (((x1 - x0) * res as f32 / 2.0).ceil().max(1.0) as u32, ((y1 - y0) * res as f32 / 2.0).ceil().max(1.0) as u32);
        s.face([x0, y0, z], [x1 - x0, 0.0, 0.0], [0.0, y1 - y0, 0.0], n, m, false);
        s.face([x0, y0, -z], [x1 - x0, 0.0, 0.0], [0.0, y1 - y0, 0.0], n, m, true);
    }
    // The hole's reveals and the outer rim.
    for (o, a, b, flip) in [
        ([-hx, -hy, -z], [2.0 * hx, 0.0, 0.0], [0.0, 0.0, thickness], false),
        ([-hx, hy, -z], [2.0 * hx, 0.0, 0.0], [0.0, 0.0, thickness], true),
        ([-hx, -hy, -z], [0.0, 2.0 * hy, 0.0], [0.0, 0.0, thickness], true),
        ([hx, -hy, -z], [0.0, 2.0 * hy, 0.0], [0.0, 0.0, thickness], false),
    ] {
        s.face(o, a, b, 4, 1, flip);
    }
    s.finish()
}

/// `n` leaf cards (a quad of two triangles, two sided), scattered in a ball, each with its own
/// vertices: a canopy.
pub fn leaf_fan(n: usize, radius: f32, leaf: f32, seed: u64) -> RawMesh {
    leaf_fan_with(n, radius, leaf, seed, false)
}

/// A canopy of identical leaf cards on a box trunk (`trunk`), the smallest tree-like mesh.
pub fn leaf_fan_with(n: usize, radius: f32, leaf: f32, seed: u64, trunk: bool) -> RawMesh {
    let mut s = Shape::default();
    if trunk {
        s.box_([-0.06 * radius, -radius, -0.06 * radius], [0.06 * radius, 0.0, 0.06 * radius], 6);
    }
    let mut state = seed;
    let mut rnd = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32) / (1u64 << 24) as f32
    };
    for _ in 0..n {
        let c = loop {
            let p = [rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0];
            if dot3(p, p) <= 1.0 {
                break [p[0] * radius, p[1] * radius, p[2] * radius];
            }
        };
        let nrm = norm3([rnd() - 0.5, rnd() - 0.5, rnd() - 0.5]);
        let t = norm3(cross3(nrm, if nrm[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }));
        let b = cross3(nrm, t);
        let o = [c[0] - 0.5 * leaf * (t[0] + b[0]), c[1] - 0.5 * leaf * (t[1] + b[1]), c[2] - 0.5 * leaf * (t[2] + b[2])];
        s.face(o, [t[0] * leaf, t[1] * leaf, t[2] * leaf], [b[0] * leaf, b[1] * leaf, b[2] * leaf], 1, 1, false);
    }
    s.finish()
}

#[test]
#[ignore = "diagnostic: prints the cut of every synthetic shape (VGFIX_CPU_OUT for images)"]
fn cpu_ab_synthetic() {
    let out = std::env::var_os("VGFIX_CPU_OUT").map(PathBuf::from);
    if let Some(o) = &out {
        std::fs::create_dir_all(o).unwrap();
    }
    for (name, mesh) in [
        ("holed_box", holed_box(32)),
        ("thin_plate", thin_plate(96, 0.04)),
        ("leaf_fan", leaf_fan(4000, 1.0, 0.08, 7)),
    ] {
        cpu_ab(name, &mesh, 768, out.as_deref());
    }
}

fn row<'a>(rows: &'a [(String, usize, ShotDiff)], cam: &str) -> &'a (String, usize, ShotDiff) {
    rows.iter().find(|r| r.0 == cam).unwrap_or_else(|| panic!("camera {cam}"))
}

/// Regression gate (thresholds from the measured numbers after the shading-term fix, with margin):
/// hard-shaped meshes must keep their silhouette and shading while simplifying well below the
/// source; a thin-walled plate with a window must collapse to a few percent; a leaf canopy keeps
/// its coverage where it is resolved.
#[test]
fn synthetic_shapes_keep_silhouette_and_simplify() {
    let cases: [(&str, RawMesh, f32); 2] = [("holed_box", holed_box(32), 0.25), ("thin_plate", thin_plate(96, 0.04), 0.10)];
    for (name, mesh, mid_ratio) in cases {
        let total = mesh.indices.len() / 3;
        let rows = cpu_ab(name, &mesh, 384, None);
        for (cam, _, d) in &rows {
            assert!(d.iou >= 0.999, "{name} {cam}: silhouette IoU {}", d.iou);
            assert!(d.normal_p95_deg <= 1.0, "{name} {cam}: normal p95 {} deg", d.normal_p95_deg);
        }
        let mid = row(&rows, "mid_a");
        assert!(
            (mid.1 as f32) <= mid_ratio * total as f32,
            "{name}: mid cut {} of {total} exceeds {}",
            mid.1,
            mid_ratio
        );
    }
    // The far canopy is some eighty pixels, a few of which are a tenth of the overlap, so what it
    // keeps there is the mean of several.
    let seeds = [7, 8, 9, 10, 11, 12, 13, 14];
    let mut far = [0.0; 2];
    for seed in seeds {
        let rows = cpu_ab("leaf_fan", &leaf_fan(4000, 1.0, 0.08, seed), 384, None);
        for cam in ["near_a", "near_b", "mid_a", "mid_b"] {
            let r = row(&rows, cam);
            assert!(r.2.iou >= 0.999, "leaf_fan {seed} {cam}: IoU {}", r.2.iou);
            assert!(r.2.area_ratio > 0.99 && r.2.area_ratio < 1.01, "leaf_fan {seed} {cam}: area {}", r.2.area_ratio);
        }
        for (sum, cam) in far.iter_mut().zip(["far_a", "vfar_a"]) {
            *sum += row(&rows, cam).2.iou / seeds.len() as f64;
        }
    }
    // Where a canopy drops below a few pixels per leaf it keeps most of its coverage.
    assert!(far[0] >= 0.9 && far[1] >= 0.83, "leaf_fan far IoU {far:?}");
}

// ── smart parts ──────────────────────────────────────────────────────────────────────────────

pub struct PartsRow {
    pub cam: String,
    pub mode: &'static str,
    pub original_tris: usize,
    pub parts_tris: usize,
    pub parts: ShotDiff,
    pub original: ShotDiff,
    pub survivors: usize,
    pub density: f32,
}

/// The parts cut of one camera (forced): the remainder's cut plus the planned instances, with
/// `colour` giving each triangle's debug colour (None: the shading normal). Uses the same
/// `PartsAsset::plan` a runtime consumer calls.
fn parts_cut(
    asset: &PartsAsset,
    rem: Option<&VgeoReader>,
    cam: &Cam,
    height: u32,
    centre: V3,
    colour: &dyn Fn(Option<usize>, u32) -> Option<V3>,
) -> (Vec<[Vert; 3]>, usize, f32, usize) {
    let scale_px = cam.scale(height);
    let plan = asset.plan_always(&PartsView { eye: cam.p, px_per_unit_at_1: scale_px, centre, tuning: PartsTuning::default() });
    let mut out = Vec::new();
    if let Some(r) = rem {
        let sel = r.select_clusters(1.0, &Projection { eye: cam.p, scale: scale_px }).unwrap();
        let mut t = cut_tris(r, &sel);
        if let Some(c) = colour(None, 0) {
            for v in t.iter_mut().flatten() {
                v.n = [c[0] * 2.0 - 1.0, c[1] * 2.0 - 1.0, c[2] * 2.0 - 1.0];
            }
        }
        out.extend(t);
    }
    let stride = asset.attribute_stride;
    for d in &plan.instances {
        let proto = &asset.prototypes[d.proto as usize];
        let lod = &proto.lods[d.lod as usize];
        let col = colour(Some(d.instance as usize), d.proto);
        let vert = |vi: u32| {
            let r = quat_rotate(d.quat, proto.positions[vi as usize]);
            let p = [r[0] * d.scale + d.translation[0], r[1] * d.scale + d.translation[1], r[2] * d.scale + d.translation[2]];
            let n = match col {
                Some(c) => [c[0] * 2.0 - 1.0, c[1] * 2.0 - 1.0, c[2] * 2.0 - 1.0],
                None => quat_rotate(d.quat, VertexAttr::decode(&proto.attributes[vi as usize * stride..]).unwrap().normal),
            };
            Vert { p, n }
        };
        for t in lod.indices.chunks_exact(3) {
            out.push([vert(t[0]), vert(t[1]), vert(t[2])]);
        }
    }
    (out, plan.instances.len(), plan.density, asset.instances.len())
}

fn proto_colour(i: u32) -> V3 {
    let x = i.wrapping_mul(2654435761).wrapping_add(12345);
    [((x >> 8) & 255) as f32 / 255.0 * 0.8 + 0.15, ((x >> 16) & 255) as f32 / 255.0 * 0.8 + 0.15, ((x >> 24) & 255) as f32 / 255.0 * 0.8 + 0.15]
}

/// Parts A/B: builds the parts blob, then compares at every camera the original cut and the parts
/// cut (forced, whatever the switch would pick) against the full mesh.
pub fn parts_ab(name: &str, mesh: &RawMesh, opts: &PartsOptions, height: u32, out: Option<&Path>) -> Option<(PartsStats, usize, usize, Vec<PartsRow>)> {
    let started = std::time::Instant::now();
    let bo = BuildOptions { content_id: [1, 2], resident_levels: 2 };
    let (blob, stats) = build_parts(&mesh.input(), &bo, opts).unwrap()?;
    let asset = PartsAsset::parse(&blob).expect("parts blob parses");
    let base = build_vgeo(&mesh.input(), &bo).unwrap();
    let r = VgeoReader::parse(&base).unwrap();
    let rem = (!asset.remainder.is_empty()).then(|| VgeoReader::parse(asset.remainder).unwrap());
    let (c, rad) = mesh.bounds();
    let full = full_tris(mesh);
    let protos_bytes: usize = asset.prototypes.iter().map(|p| p.positions.len() * 12 + p.attributes.len() + p.lods.iter().map(|l| 12 + l.indices.len() * 4 + l.tri_material.len() * 4).sum::<usize>()).sum();
    let parts_section = protos_bytes + asset.instances.len() * 44;
    println!(
        "PARTS {name}: {} tris, {} components, {} leaf-like, {} instances of {} prototypes ({} proto tris), remainder {} tris (trunk {}, unmatched leaves {}) | parts section {} KiB (+ remainder vgeo {} KiB) vs original vgeo {} KiB | {:.1} s",
        full.len(), stats.components, stats.leaf_like, stats.instanced, stats.prototypes, stats.prototype_tris,
        stats.remainder_tris, stats.trunk_tris, stats.loose_tris, parts_section / 1024, asset.remainder.len() / 1024, base.len() / 1024, started.elapsed().as_secs_f32()
    );
    let w = height * 4 / 3;
    let mut rows = Vec::new();
    for (cam_name, frac, yaw, pitch) in CAMS {
        let cam = cam_for(c, rad, frac, yaw, pitch);
        let sel = r.select_clusters(1.0, &Projection { eye: cam.p, scale: cam.scale(height) }).unwrap();
        let orig = cut_tris(&r, &sel);
        let (pt, survivors, density, _) = parts_cut(&asset, rem.as_ref(), &cam, height, c, &|_, _| None);
        let (a, b, d) = {
            let (a, (b, d)) = rayon::join(|| raster(&orig, &cam, w, height, 2), || rayon::join(|| raster(&pt, &cam, w, height, 2), || raster(&full, &cam, w, height, 2)));
            (a, b, d)
        };
        let (orig_d, parts_d) = (compare_shots(&a, &d, rad), compare_shots(&b, &d, rad));
        let leaf_px = asset.median_leaf_size * cam.scale(height) / dist3(c, cam.p).max(1e-6);
        let rem_cut = rem.as_ref().map_or(0, |rr| cut_tris(rr, &rr.select_clusters(1.0, &Projection { eye: cam.p, scale: cam.scale(height) }).unwrap()).len());
        let mode = if leaf_px <= asset.parts_leaf_px { "parts" } else { "original" };
        println!(
            "PARTS {name} {cam_name}: leaf {:.1} px -> {mode} | original {} tris iou {:.4} area {:.4} nrm p95 {:.1} | parts {} tris iou {:.4} area {:.4} nrm p95 {:.1} (density {:.2}, {} of {} instances; remainder cut {})",
            leaf_px, orig.len(), orig_d.iou, orig_d.area_ratio, orig_d.normal_p95_deg, pt.len(), parts_d.iou, parts_d.area_ratio, parts_d.normal_p95_deg,
            density, survivors, asset.instances.len(), rem_cut
        );
        if let Some(o) = out {
            let fr = focus_rect(&d);
            // Debug sheet: shading | prototype colours | part vs trunk | thinning rank | original (full) | diff.
            let shade = |t: &[[Vert; 3]]| focus(&shot_image(&raster(t, &cam, w, height, 2)), fr);
            let by_proto = parts_cut(&asset, rem.as_ref(), &cam, height, c, &|i, p| Some(if i.is_some() { proto_colour(p) } else { [0.35, 0.3, 0.25] })).0;
            let part_trunk = parts_cut(&asset, rem.as_ref(), &cam, height, c, &|i, _| Some(if i.is_some() { [0.2, 0.8, 0.3] } else { [0.6, 0.4, 0.2] })).0;
            let nn = asset.instances.len().max(1) as f32;
            let _ = nn;
            let rank_view = parts_cut(&asset, rem.as_ref(), &cam, height, c, &|i, _| {
                Some(match i {
                    Some(i) => ramp(asset.instances[i].rank as f32 / 4294967296.0),
                    None => [0.3, 0.3, 0.3],
                })
            })
            .0;
            let diff = RgbImage::from_fn(w, height, |x, y| {
                let k = (y * w + x) as usize;
                let dc = (b.cov[k] - d.cov[k]).abs();
                let both = b.cov[k] > 0.5 && d.cov[k] > 0.5;
                let ang = if both { dot3(b.nrm[k], d.nrm[k]).clamp(-1.0, 1.0).acos().to_degrees() } else { 0.0 };
                let (rr, gg) = ((dc * 255.0) as u8, ((ang / 30.0).min(1.0) * 255.0) as u8);
                image::Rgb([rr.max(gg), gg, if both { 40 } else { 0 }])
            });
            let sheet = hstack(&[
                focus(&shot_image(&a), fr),
                shade(&pt),
                shade(&by_proto),
                shade(&part_trunk),
                shade(&rank_view),
                focus(&shot_image(&d), fr),
                focus(&diff, fr),
            ]);
            sheet
                .save(o.join(format!("{name}_{cam_name}_parts_original-parts-prototypes-trunk-thinningrank-full-diff.png")))
                .unwrap();
        }
        rows.push(PartsRow { cam: cam_name.to_string(), mode, original_tris: orig.len(), parts_tris: pt.len(), parts: parts_d, original: orig_d, survivors, density });
    }
    Some((stats, parts_section, base.len(), rows))
}

fn dist3(a: V3, b: V3) -> f32 {
    let d = sub3(a, b);
    dot3(d, d).sqrt()
}

#[test]
#[ignore = "diagnostic: VGFIX_MESHES=name=path;..., VGFIX_CPU_OUT=<dir>, VGFIX_TOL (default 0.06)"]
fn parts_ab_real_meshes() {
    let list = std::env::var("VGFIX_MESHES").expect("VGFIX_MESHES");
    let out = std::env::var_os("VGFIX_CPU_OUT").map(PathBuf::from);
    if let Some(o) = &out {
        std::fs::create_dir_all(o).unwrap();
    }
    let mut opts = PartsOptions::default();
    if let Some(t) = std::env::var("VGFIX_TOL").ok().and_then(|v| v.parse().ok()) {
        opts.tolerance = t;
    }
    for item in list.split(';').filter(|s| !s.is_empty()) {
        let (name, path) = item.split_once('=').unwrap();
        let mesh = read_mesh(Path::new(path));
        if parts_ab(name, &mesh, &opts, 768, out.as_deref()).is_none() {
            println!("PARTS {name}: nothing groups");
        }
    }
}

fn single(rows: &[PartsRow], cam: &str) -> usize {
    rows.iter().position(|r| r.cam == cam).unwrap()
}

/// Smart parts on a synthetic tree (identical leaf cards at random orientations on a trunk): every
/// leaf must group into one prototype, the trunk stays in the remainder, the blob is deterministic
/// and round-trips, thinning is stable and keeps area, and the parts cut keeps the silhouette.
#[test]
fn smart_parts_group_identical_leaves_and_keep_coverage() {
    let mesh = leaf_fan_with(3000, 1.0, 0.1, 11, true);
    let bo = BuildOptions { content_id: [1, 2], resident_levels: 2 };
    let o = PartsOptions::default();
    let (blob, stats) = build_parts(&mesh.input(), &bo, &o).unwrap().expect("groups");
    let (blob2, _) = build_parts(&mesh.input(), &bo, &o).unwrap().unwrap();
    assert_eq!(blob, blob2, "deterministic");
    assert_eq!(stats.prototypes, 1, "one prototype for identical leaves, got {}", stats.prototypes);
    assert_eq!(stats.instanced, 3000);
    assert_eq!(stats.remainder_tris, 432, "trunk box only");
    let asset = PartsAsset::parse(&blob).unwrap();
    assert_eq!(asset.instances.len(), 3000);
    assert!(asset.instances.iter().all(|i| (i.scale - 1.0).abs() < 0.02), "equal leaves keep scale 1");
    // Thinning: stable (a lower density keeps a subset) and area-preserving.
    for (hi, lo) in [(1.0f32, 0.5f32), (0.5, 0.25)] {
        let a: Vec<bool> = asset.instances.iter().map(|i| survives(i.rank, hi)).collect();
        assert!(asset.instances.iter().zip(&a).all(|(i, &keep_hi)| !survives(i.rank, lo) || keep_hi), "subset");
    }
    let n = asset.instances.len() as f32;
    for d in [0.5f32, 0.25] {
        let kept = asset.instances.iter().filter(|i| survives(i.rank, d)).count() as f32;
        let area = kept * survivor_scale(d).powi(2) / n;
        assert!((area - 1.0).abs() < 0.08, "density {d}: area kept {area}");
    }
    // The plan: the original while leaves are large, parts below the switch, tuning overrides win.
    let view = |dist: f32, tuning: PartsTuning| PartsView { eye: [0.0, 0.0, dist], px_per_unit_at_1: 700.0, centre: [0.0; 3], tuning };
    let near = asset.plan(&view(1.5, PartsTuning::default()));
    assert!(!near.use_parts && near.instances.is_empty(), "large leaves keep the original (leaf {} px)", near.leaf_px);
    let far = asset.plan(&view(150.0, PartsTuning::default()));
    assert!(far.use_parts && far.density < 1.0 && !far.instances.is_empty() && far.instances.len() < 3000);
    let kept = asset.plan(&view(150.0, PartsTuning { min_leaf_px: Some(0.1), ..Default::default() }));
    assert_eq!(kept.instances.len(), 3000, "a low min_leaf_px keeps every instance");
    let forced = asset.plan(&view(1.5, PartsTuning { parts_leaf_px: Some(1000.0), ..Default::default() }));
    assert!(forced.use_parts, "the override moves the switch");
    // The parts cut against the full mesh, forced, at 384 px.
    let (_, _, _, rows) = parts_ab("canopy", &mesh, &o, 384, None).unwrap();
    for cam in ["near_a", "mid_a"] {
        let r = &rows[single(&rows, cam)];
        assert!(r.parts.iou >= 0.985, "{cam}: parts IoU {}", r.parts.iou);
        assert!((r.parts.area_ratio - 1.0).abs() < 0.03, "{cam}: area {}", r.parts.area_ratio);
    }
}

#[test]
#[ignore = "diagnostic: VGFIX_CPU_OUT=<dir> writes the parts debug sheets of the synthetic tree"]
fn parts_ab_synthetic() {
    let out = std::env::var_os("VGFIX_CPU_OUT").map(PathBuf::from);
    if let Some(o) = &out {
        std::fs::create_dir_all(o).unwrap();
    }
    parts_ab("canopy", &leaf_fan_with(6000, 1.0, 0.07, 11, true), &PartsOptions::default(), 768, out.as_deref());
}

// ── textures ─────────────────────────────────────────────────────────────────────────────────

/// A picture and its halvings.
struct Texture {
    mips: Vec<image::Rgb32FImage>,
    /// Its cut-out, where it has one.
    alpha: Option<image::GrayImage>,
}

impl Texture {
    fn open(path: &Path) -> Self {
        let picture = image::open(path).unwrap();
        let alpha = picture.color().has_alpha().then(|| {
            let p = picture.to_rgba8();
            image::GrayImage::from_fn(p.width(), p.height(), |x, y| image::Luma([p.get_pixel(x, y).0[3]]))
        });
        let mut mips = vec![picture.to_rgb32f()];
        while mips.last().unwrap().width().min(mips.last().unwrap().height()) > 1 {
            let m = mips.last().unwrap();
            let half = image::Rgb32FImage::from_fn(m.width() / 2, m.height() / 2, |x, y| {
                let p = |dx, dy| m.get_pixel(2 * x + dx, 2 * y + dy).0;
                let q = [p(0, 0), p(1, 0), p(0, 1), p(1, 1)];
                image::Rgb([0, 1, 2].map(|c| q.iter().map(|p| p[c]).sum::<f32>() / 4.0))
            });
            mips.push(half);
        }
        Self { mips, alpha }
    }

    /// Whether the cut-out leaves something there.
    fn solid(&self, uv: [f32; 2]) -> bool {
        self.alpha.as_ref().is_none_or(|a| {
            let at = |u: f32, n: u32| ((u.rem_euclid(1.0) * n as f32) as u32).min(n - 1);
            a.get_pixel(at(uv[0], a.width()), at(uv[1], a.height())).0[0] >= 85
        })
    }

    fn texel(&self, uv: [f32; 2], mip: f32) -> V3 {
        let m = &self.mips[(mip.max(0.0).round() as usize).min(self.mips.len() - 1)];
        let at = |u: f32, n: u32| ((u.rem_euclid(1.0) * n as f32) as u32).min(n - 1);
        m.get_pixel(at(uv[0], m.width()), at(uv[1], m.height())).0
    }
}

type UvTri = [(V3, [f32; 2]); 3];

/// Coverage and colour of every pixel, 4 x 4 samples each. A triangle reads the mip its own
/// texture density asks for, as a GPU does: one reaching across charts reads a very coarse one.
fn textured(tris: &[UvTri], tex: &Texture, cam: &Cam, w: u32, h: u32) -> Vec<(f32, V3)> {
    const SS: u32 = 4;
    let (sw, sh) = (w * SS, h * SS);
    let f = cam.forward();
    let right = norm3(cross3(f, [0.0, 1.0, 0.0]));
    let up = cross3(right, f);
    let scale = cam.scale(sh);
    let size = (tex.mips[0].width() as f32, tex.mips[0].height() as f32);
    let mut hits = vec![(f32::INFINITY, [0f32; 3]); (sw * sh) as usize];
    for t in tris {
        let s = t.map(|(p, _)| {
            let d = sub3(p, cam.p);
            let z = dot3(d, f);
            [sw as f32 * 0.5 + dot3(d, right) / z * scale, sh as f32 * 0.5 - dot3(d, up) / z * scale, z]
        });
        let cross = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let q = s.map(|s| [s[0], s[1]]);
        let area = cross(q[0], q[1], q[2]);
        if area.abs() < 1e-9 || s.iter().any(|s| s[2] < 0.05) {
            continue;
        }
        let texels = cross(t[0].1, t[1].1, t[2].1).abs() * size.0 * size.1;
        let mip = 0.5 * (texels * (SS * SS) as f32 / area.abs()).max(1e-9).log2();
        let range = |k: usize, n: u32| {
            let (a, b) = (q[0][k].min(q[1][k]).min(q[2][k]), q[0][k].max(q[1][k]).max(q[2][k]));
            (a.floor().max(0.0) as u32, b.ceil().clamp(0.0, n as f32) as u32)
        };
        let ((x0, x1), (y0, y1)) = (range(0, sw), range(1, sh));
        for y in y0..y1 {
            for x in x0..x1 {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                let b = [cross(q[1], q[2], p) / area, cross(q[2], q[0], p) / area, cross(q[0], q[1], p) / area];
                if b.iter().any(|&b| b < 0.0) {
                    continue;
                }
                let z = 1.0 / (b[0] / s[0][2] + b[1] / s[1][2] + b[2] / s[2][2]);
                let hit = &mut hits[(y * sw + x) as usize];
                if z < hit.0 {
                    let uv = [0, 1].map(|c| (0..3).map(|k| t[k].1[c] * b[k] / s[k][2]).sum::<f32>() * z);
                    if tex.solid(uv) {
                        *hit = (z, tex.texel(uv, mip));
                    }
                }
            }
        }
    }
    let pixel = |i: u32| {
        let (x, y) = (i % w, i / w);
        let (mut n, mut c) = (0f32, [0f32; 3]);
        for s in 0..SS * SS {
            let hit = hits[((y * SS + s / SS) * sw + x * SS + s % SS) as usize];
            if hit.0.is_finite() {
                n += 1.0;
                c = [0, 1, 2].map(|k| c[k] + hit.1[k]);
            }
        }
        (n / (SS * SS) as f32, c.map(|c| c / n.max(1.0)))
    };
    (0..w * h).map(pixel).collect()
}

/// Mean, 95th and 99th percentile of the colour difference (0..255, the largest channel) of the
/// pixels both cover fully.
fn colour_off(a: &[(f32, V3)], b: &[(f32, V3)]) -> [f32; 3] {
    let mut off: Vec<f32> = a
        .iter()
        .zip(b)
        .filter(|(a, b)| a.0 > 0.99 && b.0 > 0.99)
        .map(|(a, b)| (0..3).map(|k| (a.1[k] - b.1[k]).abs() * 255.0).fold(0.0, f32::max))
        .collect();
    off.sort_unstable_by(f32::total_cmp);
    let at = |s: f32| off.get(((off.len().max(1) - 1) as f32 * s) as usize).copied().unwrap_or(0.0);
    [off.iter().sum::<f32>() / off.len().max(1) as f32, at(0.95), at(0.99)]
}

/// Whether the cuts show other texels than the full mesh: `VGFIX_MESHES` as for
/// [`cpu_ab_real_meshes`] with `VGFIX_TEXTURES` (name=picture;...), at 1080 px high and an error
/// of 1.33 px. Beside it what moving the camera by half a pixel changes in the full mesh.
#[test]
#[ignore = "real assets: VGFIX_MESHES and VGFIX_TEXTURES"]
fn cpu_textures_real_meshes() {
    let list = |v: &str| -> Vec<(String, String)> {
        let v = std::env::var(v).unwrap();
        v.split(';').filter_map(|s| s.split_once('=')).map(|(a, b)| (a.into(), b.into())).collect()
    };
    let out = std::env::var_os("VGFIX_CPU_OUT").map(PathBuf::from);
    let textures = list("VGFIX_TEXTURES");
    for (name, path) in list("VGFIX_MESHES") {
        let tex = Texture::open(Path::new(&textures.iter().find(|t| t.0 == name).unwrap().1));
        let mesh = read_mesh(Path::new(&path));
        let bytes = build_vgeo(&mesh.input(), &BuildOptions { content_id: [1, 2], resident_levels: 2 }).unwrap();
        let r = VgeoReader::parse(&bytes).unwrap();
        let (c, rad) = mesh.bounds();
        let stride = helio_vg_format::ATTR_STRIDE as usize;
        let uv = |a: &[u8], i: usize| VertexAttr::decode(&a[i * stride..]).unwrap().uv0;
        let full: Vec<UvTri> = mesh
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]].map(|i| (mesh.positions[i as usize], uv(&mesh.attributes, i as usize))))
            .collect();
        let (w, h) = (1440, 1080);
        for (cam_name, frac, yaw, pitch) in CAMS {
            let cam = cam_for(c, rad, frac, yaw, pitch);
            let sel = r.select_clusters(1.33, &Projection { eye: cam.p, scale: cam.scale(h) }).unwrap();
            let mut cut: Vec<UvTri> = Vec::new();
            for s in &sel {
                let d = r.decode(s).unwrap();
                cut.extend(d.tris.iter().map(|t| t.map(|i| (d.positions[i as usize], uv(&d.attributes, i as usize)))));
            }
            let moved = Cam { p: cam.p, yaw: cam.yaw + 0.5 / cam.scale(h), pitch };
            let ((a, b), shifted) = rayon::join(
                || rayon::join(|| textured(&cut, &tex, &cam, w, h), || textured(&full, &tex, &cam, w, h)),
                || textured(&full, &tex, &moved, w, h),
            );
            let (off, floor) = (colour_off(&a, &b), colour_off(&shifted, &b));
            println!(
                "CPUAB {name} {cam_name}: {} of {} tris | colour off mean {:.2} p95 {:.1} p99 {:.1} | half a pixel moved {:.2} {:.1} {:.1}",
                cut.len(), full.len(), off[0], off[1], off[2], floor[0], floor[1], floor[2]
            );
            if let Some(out) = &out {
                std::fs::create_dir_all(out).unwrap();
                let half = ((frac * h as f32 * 0.55) as u32).clamp(24, h / 2);
                let picture = |s: &[(f32, V3)]| {
                    RgbImage::from_fn(2 * half, 2 * half, |x, y| {
                        let (cover, c) = s[((y + h / 2 - half) * w + x + w / 2 - half) as usize];
                        image::Rgb(c.map(|c| ((c * cover + 0.55 * (1.0 - cover)) * 255.0) as u8))
                    })
                };
                let sheet = hstack(&[picture(&a), picture(&b)]);
                let grow = (512 / (2 * half)).max(1);
                let sheet = image::imageops::resize(&sheet, sheet.width() * grow, sheet.height() * grow, image::imageops::FilterType::Nearest);
                sheet.save(out.join(format!("{name}_{cam_name}_textured_cut-left_full-right.png"))).unwrap();
            }
        }
    }
}

/// What the levels are worth from afar: `VGFIX_MESHES` and `VGFIX_TEXTURES` as for
/// [`cpu_textures_real_meshes`], one view of the mesh 2048 px across and then half of that five
/// times, at an error of 1.33 px. Triangles, the area covered and its mean colour against the full mesh.
#[test]
#[ignore = "real assets: VGFIX_MESHES and VGFIX_TEXTURES"]
fn cpu_ladder_real_meshes() {
    let list = |v: &str| -> Vec<(String, String)> {
        let v = std::env::var(v).unwrap();
        v.split(';').filter_map(|s| s.split_once('=')).map(|(a, b)| (a.into(), b.into())).collect()
    };
    let out = std::env::var_os("VGFIX_CPU_OUT").map(PathBuf::from);
    let textures = list("VGFIX_TEXTURES");
    let keep = std::env::var_os("VGFIX_KEEP_COVER").is_some();
    for (name, path) in list("VGFIX_MESHES") {
        let tex = textures.iter().find(|t| t.0 == name).map(|t| Texture::open(Path::new(&t.1)));
        let tex = tex.unwrap_or_else(|| Texture { mips: vec![image::Rgb32FImage::from_pixel(1, 1, image::Rgb([0.5; 3]))], alpha: None });
        let mesh = read_mesh(Path::new(&path));
        let options = BuildOptions { content_id: [1, 2], resident_levels: 2 };
        let started = std::time::Instant::now();
        let bytes = build_vgeo_observed(&mesh.input(), None, &options, keep, &mut |_| {}).unwrap();
        let took = started.elapsed().as_secs_f32();
        let r = VgeoReader::parse(&bytes).unwrap();
        let (c, rad) = mesh.bounds();
        let stride = helio_vg_format::ATTR_STRIDE as usize;
        let uv = |a: &[u8], i: usize| VertexAttr::decode(&a[i * stride..]).unwrap().uv0;
        let full: Vec<UvTri> = mesh
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]].map(|i| (mesh.positions[i as usize], uv(&mesh.attributes, i as usize))))
            .collect();
        println!("LADDER {name}: {} tris, radius {rad:.2} m, {} pages, {took:.1} s", full.len(), r.header.asset.page_count);
        for size in [2048u32, 1024, 512, 256, 128, 64] {
            let h = (size as f32 / 0.9) as u32;
            let cam = cam_for(c, rad, 0.9, 0.6, -0.35);
            let sel = r.select_clusters(1.33, &Projection { eye: cam.p, scale: cam.scale(h) }).unwrap();
            let mut cut: Vec<UvTri> = Vec::new();
            let mut error = 0.0f32;
            for s in &sel {
                error = error.max(s.cluster.self_error);
                let d = r.decode(s).unwrap();
                cut.extend(d.tris.iter().map(|t| t.map(|i| (d.positions[i as usize], uv(&d.attributes, i as usize)))));
            }
            let (a, b) = rayon::join(|| textured(&cut, &tex, &cam, h, h), || textured(&full, &tex, &cam, h, h));
            let total = |s: &[(f32, V3)]| {
                let n: f32 = s.iter().map(|s| s.0).sum();
                (n, [0, 1, 2].map(|k| s.iter().map(|s| s.0 * s.1[k]).sum::<f32>() / n.max(1e-9) * 255.0))
            };
            let ((ca, ma), (cb, mb)) = (total(&a), total(&b));
            let both: f32 = a.iter().zip(&b).map(|(a, b)| a.0.min(b.0)).sum();
            let any: f32 = a.iter().zip(&b).map(|(a, b)| a.0.max(b.0)).sum();
            println!(
                "LADDER {name} {size:5} px: {:8} tris ({:.2} a covered px), largest error {error:.4} m | area {:.3} overlap {:.3} | colour {:.0} {:.0} {:.0} for {:.0} {:.0} {:.0}",
                cut.len(), cut.len() as f32 / cb, ca / cb, both / any, ma[0], ma[1], ma[2], mb[0], mb[1], mb[2]
            );
            if let Some(out) = &out {
                std::fs::create_dir_all(out).unwrap();
                let picture = |s: &[(f32, V3)]| {
                    RgbImage::from_fn(h, h, |x, y| {
                        let (cover, c) = s[(y * h + x) as usize];
                        image::Rgb(c.map(|c| ((c * cover + 0.75 * (1.0 - cover)) * 255.0) as u8))
                    })
                };
                let sheet = hstack(&[picture(&a), picture(&b)]);
                let grow = (1100 / h).max(1);
                let sheet = image::imageops::resize(&sheet, sheet.width() * grow, sheet.height() * grow, image::imageops::FilterType::Nearest);
                sheet.save(out.join(format!("{name}_{size:04}_cut-left_full-right.png"))).unwrap();
            }
        }
    }
}
