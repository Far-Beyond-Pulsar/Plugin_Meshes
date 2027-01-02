//! `vg_cull_bounds.wgsl` against brute force: the functions the cull rejects a cluster with never
//! reject what a point inside the bound contradicts, and are no looser than they need to be.
//!
//! Random bounds (spheres, boxes of clusters under rotated, scaled, sheared and mirrored
//! transforms, flat ones, grown ones) through random perspective, off-centre and orthographic
//! views; the shader's answers are read back and checked against points of the bounds projected in
//! `f64`, and against every pixel of a random depth image.

use glam::{DMat4, DVec3, Mat4, Vec3};
use wgpu::util::DeviceExt;

const CASES: usize = 4096;
/// Odd on both axes: every level of the pyramid has a rest.
const SCREEN: [u32; 2] = [227, 131];
const NEAR: f32 = 0.1;

const HARNESS: &str = "
struct Case {
    vp: mat4x4<f32>,
    m: mat4x4<f32>,
    center: vec3<f32>,
    growth: f32,
    half: vec3<f32>,
    radius: f32,
    plane: vec4<f32>,
    eye: vec3<f32>,
    pad: f32,
}
struct Answer {
    rect: vec4<f32>,
    ok: u32,
    near_z: f32,
    outside: u32,
    crosses: u32,
    hidden: u32,
    px_per_unit: f32,
    radius: f32,
    // Bit i: outside plane i of the view.
    outside_view: u32,
}
@group(0) @binding(0) var<storage, read> cases: array<Case>;
@group(0) @binding(1) var<storage, read_write> answers: array<Answer>;
@group(0) @binding(2) var hiz: texture_2d<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = cases[id.x];
    var b = bound_sphere(c.center, c.radius);
    if c.radius < 0.0 {
        b = bound_cluster(VgClusterBounds(c.center, 0.0, c.half), c.m, c.growth);
    }
    let r = bound_rect(b, c.vp);
    var a: Answer;
    a.rect = vec4<f32>(r.lo, r.hi);
    a.ok = u32(r.ok);
    a.near_z = r.near_z;
    a.outside = u32(bound_outside(b, c.plane));
    a.crosses = u32(bound_crosses(b, c.plane));
    a.hidden = u32(hiz_hides(hiz, r));
    a.px_per_unit = bound_px_per_unit(b, c.vp, c.eye, NEAR, 100.0);
    a.radius = bound_radius(b);
    for (var i = 0u; i < 5u; i++) {
        a.outside_view |= u32(bound_outside(b, frustum_plane(c.vp, i, 1.0))) << i;
    }
    answers[id.x] = a;
}
";

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Case {
    vp: Mat4,
    m: Mat4,
    center: Vec3,
    growth: f32,
    half: Vec3,
    /// Of a sphere; negative for a box.
    radius: f32,
    plane: glam::Vec4,
    eye: Vec3,
    pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Answer {
    rect: [f32; 4],
    ok: u32,
    near_z: f32,
    outside: u32,
    crosses: u32,
    hidden: u32,
    px_per_unit: f32,
    radius: f32,
    outside_view: u32,
}

struct Random(u32);
impl Random {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
    fn within(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }
    fn vector(&mut self, r: f32) -> Vec3 {
        Vec3::new(self.within(-r, r), self.within(-r, r), self.within(-r, r))
    }
    /// Uniform over the sphere's surface.
    fn direction(&mut self) -> Vec3 {
        loop {
            let v = self.vector(1.0);
            if v.length_squared() > 0.01 && v.length_squared() <= 1.0 {
                return v.normalize();
            }
        }
    }
}

/// An infinite reversed-Z projection shifted off centre (jitter, a headset's eye).
fn perspective(f: f32, aspect: f32, shift: [f32; 2]) -> Mat4 {
    Mat4::from_cols_array(&[
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        shift[0],
        shift[1],
        0.0,
        -1.0,
        0.0,
        0.0,
        NEAR,
        0.0,
    ])
}

fn case(r: &mut Random, i: usize) -> Case {
    let eye = r.vector(20.0);
    let turn = Mat4::from_quat(glam::Quat::from_axis_angle(
        r.direction(),
        r.within(0.0, 6.0),
    ));
    let view = turn * Mat4::from_translation(-eye);
    let vp = if i % 16 == 15 {
        // Reversed orthographic: depth 1 at the eye's plane, 0 at 100.
        let s = r.within(0.02, 0.2);
        Mat4::from_cols_array(&[
            s, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 1.0, 1.0,
        ]) * view
    } else {
        perspective(
            r.within(0.7, 4.0),
            227.0 / 131.0,
            [r.within(-0.3, 0.3), r.within(-0.3, 0.3)],
        ) * view
    };
    // Mostly in front of the eye and near the screen, some anywhere (across the eye's plane too).
    let depth = 0.2 * 300.0f32.powf(r.unit());
    let ahead = view
        .inverse()
        .transform_point3(Vec3::new(r.within(-0.9, 0.9), r.within(-0.6, 0.6), -1.0) * depth);
    let at = if i.is_multiple_of(8) {
        eye + r.vector(4.0)
    } else {
        ahead
    };
    let size = depth * 0.003 * 200.0f32.powf(r.unit());
    let mut m = Mat4::from_quat(glam::Quat::from_axis_angle(
        r.direction(),
        r.within(0.0, 6.0),
    )) * Mat4::from_scale(Vec3::new(
        r.within(0.3, 2.0),
        r.within(0.3, 2.0),
        r.within(0.3, 2.0) * if i.is_multiple_of(5) { -1.0 } else { 1.0 },
    ));
    if i.is_multiple_of(3) {
        m.y_axis += m.x_axis * r.within(-1.0, 1.0);
    }
    let center = r.vector(1.0);
    m.w_axis = (at - m.transform_vector3(center)).extend(1.0);
    let half = Vec3::new(
        size,
        size * r.unit(),
        if i % 4 == 1 { 0.0 } else { size * r.unit() },
    );
    let sphere = i.is_multiple_of(4);
    Case {
        vp,
        m,
        center: if sphere { at } else { center },
        growth: if i % 6 == 1 { size * r.unit() } else { 0.0 },
        half,
        radius: if sphere { size } else { -1.0 },
        plane: r.direction().extend(r.within(-20.0, 20.0)),
        eye,
        pad: 0.0,
    }
}

/// Points of a case's bound: its extremes and random ones inside, with what grows it.
fn points(c: &Case, r: &mut Random) -> Vec<DVec3> {
    if c.radius >= 0.0 {
        return (0..200)
            .map(|_| (c.center.as_dvec3()) + r.direction().as_dvec3() * f64::from(c.radius))
            .collect();
    }
    let m: DMat4 = c.m.as_dmat4();
    let mut out = Vec::new();
    for k in 0..8 {
        let s = DVec3::new(
            f64::from(k & 1),
            f64::from(k >> 1 & 1),
            f64::from(k >> 2 & 1),
        ) * 2.0
            - 1.0;
        let p = m.transform_point3(c.center.as_dvec3() + s * c.half.as_dvec3());
        out.push(p);
        for _ in 0..if c.growth > 0.0 { 24 } else { 0 } {
            out.push(p + r.direction().as_dvec3() * f64::from(c.growth));
        }
    }
    out
}

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    pollster::block_on(adapter.request_device(&Default::default())).ok()
}

/// The pyramid of a depth image as `helio_pass_hiz` builds it: texel `min(p >> level, size - 1)`
/// is the farthest depth of its pixels.
fn pyramid(device: &wgpu::Device, queue: &wgpu::Queue, pixels: &[f32]) -> wgpu::Texture {
    let [w, h] = SCREEN;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pyramid"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: w.max(h).ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    for level in 0..texture.mip_level_count() {
        let (lw, lh) = ((w >> level).max(1), (h >> level).max(1));
        let mut texels = vec![1.0f32; (lw * lh) as usize];
        for y in 0..h {
            for x in 0..w {
                let t = &mut texels
                    [((y >> level).min(lh - 1) * lw + (x >> level).min(lw - 1)) as usize];
                *t = t.min(pixels[(y * w + x) as usize]);
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                mip_level: level,
                ..texture.as_image_copy()
            },
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(lw * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: lw,
                height: lh,
                depth_or_array_layers: 1,
            },
        );
    }
    texture
}

fn run(device: &wgpu::Device, queue: &wgpu::Queue, cases: &[Case], pixels: &[f32]) -> Vec<Answer> {
    let source = format!(
        "//!use helio_prelude\n{}\n{}\nconst NEAR: f32 = {NEAR:?};\n{HARNESS}",
        helio_vg_format::WGSL,
        helio_pass_vg_cull::bounds_wgsl()
    );
    let module = helio_core::shader::module(device, "bounds", source.as_str());
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("bounds"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cases"),
        contents: bytemuck::cast_slice(cases),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = (cases.len() * std::mem::size_of::<Answer>()) as u64;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("answers"),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let output = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let hiz = pyramid(device, queue, pixels).create_view(&Default::default());
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bounds"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&hiz),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((cases.len() as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let answers =
        bytemuck::cast_slice(&readback.slice(..).get_mapped_range().expect("mapped")).to_vec();
    answers
}

#[test]
fn a_bound_never_ends_inside_what_it_stands_for() {
    let Some((device, queue)) = gpu() else {
        eprintln!("skipping: no adapter");
        return;
    };
    let mut r = Random(0x1357_9bdf);
    let cases: Vec<Case> = (0..CASES).map(|i| case(&mut r, i)).collect();
    // Depth in blocks, so large and small rectangles are hidden and not.
    let [w, h] = SCREEN;
    let blocks: Vec<f32> = (0..64 * 64).map(|_| r.unit().powi(2)).collect();
    let pixels: Vec<f32> = (0..w * h)
        .map(|p| blocks[((p / w / 29) * 64 + p % w / 23) as usize].max(r.unit() * 0.05))
        .collect();
    let answers = run(&device, &queue, &cases, &pixels);

    let (mut on_screen, mut hidden, mut hideable, mut slack) = (0, 0, 0, Vec::new());
    for (i, (c, a)) in cases.iter().zip(&answers).enumerate() {
        let vp = c.vp.as_dmat4();
        let points = points(c, &mut r);
        let at = |p: DVec3| f64::from(c.plane.w) + c.plane.truncate().as_dvec3().dot(p);
        let e = 1.0e-4;
        if a.outside != 0 {
            assert!(
                points.iter().all(|&p| at(p) < e),
                "case {i}: outside a plane it reaches"
            );
        } else if points.iter().all(|&p| at(p) < -e) && c.growth == 0.0 && c.radius < 0.0 {
            panic!("case {i}: a box wholly outside is not found so");
        }
        if points.iter().any(|&p| at(p) < -e) && points.iter().any(|&p| at(p) > e) {
            assert!(
                a.crosses != 0,
                "case {i}: does not cross a plane it has points on both sides of"
            );
        }
        let centre = if c.radius >= 0.0 {
            c.center.as_dvec3()
        } else {
            c.m.as_dmat4().transform_point3(c.center.as_dvec3())
        };
        for &p in &points {
            assert!(
                p.distance(centre) <= f64::from(a.radius) * 1.0001 + 1.0e-5,
                "case {i}: radius"
            );
        }

        let clip: Vec<glam::DVec4> = points.iter().map(|p| vp * p.extend(1.0)).collect();
        let uv = |q: &glam::DVec4| [q.x / q.w * 0.5 + 0.5, 0.5 - q.y / q.w * 0.5];
        if clip.iter().any(|q| q.w <= 0.0) {
            assert!(
                a.ok == 0 && a.hidden == 0,
                "case {i}: judged across the eye's plane"
            );
            assert!(
                a.px_per_unit > 1.0e37,
                "case {i}: an edge length across the eye's plane"
            );
            continue;
        }
        let ends = |k: usize| {
            clip.iter()
                .map(|q| uv(q)[k])
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                    (l.min(v), h.max(v))
                })
        };
        let (x, y) = (ends(0), ends(1));
        if a.ok == 0 {
            // Off screen (or its bound, which a grown or round one has beyond these points, meets
            // the eye's plane, where nothing is judged).
            assert_eq!(a.hidden, 0, "case {i}");
            continue;
        }
        on_screen += 1;
        let nearest = clip.iter().map(|q| q.z / q.w).fold(0.0, f64::max).min(1.0);
        assert!(
            f64::from(a.near_z) >= nearest * (1.0 - 1.0e-4) - 1.0e-6,
            "case {i}: {} is behind {nearest}",
            a.near_z
        );
        let [lx, ly, hx, hy] = a.rect.map(f64::from);
        let e = 2.0e-4 * (1.0 + x.1.abs().max(x.0.abs()).max(y.1.abs()).max(y.0.abs()));
        assert!(
            lx <= x.0 + e && hx >= x.1 - e && ly <= y.0 + e && hy >= y.1 - e,
            "case {i}: {:?} does not hold {x:?} {y:?}",
            a.rect
        );
        // A box's rectangle is its corners', a sphere's its outline's.
        if c.growth == 0.0 {
            if c.radius < 0.0 {
                assert!(
                    (lx - x.0).abs() < e
                        && (hx - x.1).abs() < e
                        && (ly - y.0).abs() < e
                        && (hy - y.1).abs() < e,
                    "case {i}: loose {:?} {x:?} {y:?}",
                    a.rect
                );
            } else if clip.iter().all(|q| q.w > 2.0 * f64::from(c.radius)) {
                // (Nearer, 200 points are too few to find the outline by.)
                slack.push((hx - lx) / (x.1 - x.0).max(1.0e-9));
            }
        }

        // The pixels the points' rectangle touches.
        let px = |v: f64, n: u32| ((v * f64::from(n)).floor().max(0.0) as u32).min(n - 1);
        let (x0, x1, y0, y1) = (px(x.0, w), px(x.1, w), px(y.0, h), px(y.1, h));
        let mut farthest = f32::INFINITY;
        for v in y0..=y1 {
            for u in x0..=x1 {
                farthest = farthest.min(pixels[(v * w + u) as usize]);
            }
        }
        if a.hidden != 0 {
            hidden += 1;
            let on = x.1 >= 0.0 && x.0 <= 1.0 && y.1 >= 0.0 && y.0 <= 1.0;
            assert!(
                !on || f64::from(farthest) >= nearest,
                "case {i}: hidden behind {farthest}, but it reaches {nearest}"
            );
        }
        hideable += u32::from(f64::from(farthest) > nearest * 1.001);

        // No segment inside is longer on screen than its length times the bound.
        for _ in 0..40 {
            let k = |r: &mut Random| (r.unit() * clip.len() as f32) as usize % clip.len();
            let (p, q) = (k(&mut r), k(&mut r));
            let on = |c: &glam::DVec4| c.truncate().truncate() / c.w;
            let f = vp.transpose().y_axis.truncate();
            let ahead = vp.transpose().w_axis.truncate();
            if ahead.length_squared() < 0.5 {
                assert!(a.px_per_unit > 1.0e37, "case {i}: orthographic");
                break;
            }
            // `px` = 100 pixels a unit of slope: undo each axis' own focal length and shift.
            let fy = (f - ahead * f.dot(ahead)).length();
            let row = vp.transpose().x_axis.truncate();
            let fx = (row - ahead * row.dot(ahead)).length();
            let d = (on(&clip[p]) - on(&clip[q])) / glam::DVec2::new(fx, fy) * 100.0;
            let length = points[p].distance(points[q]);
            assert!(
                d.length() <= length * f64::from(a.px_per_unit) * 1.001 + 1.0e-3,
                "case {i}: {} px over {length} units at {}",
                d.length(),
                a.px_per_unit
            );
        }
    }
    let worst = slack.iter().copied().fold(0.0, f64::max);
    println!("{on_screen} on screen, {hidden} hidden of {hideable} that could be, spheres at most {worst:.3} times their outline");
    assert!(on_screen > CASES / 2, "{on_screen}");
    assert!(
        worst < 1.1,
        "a sphere's rectangle is {worst} times its outline"
    );
    // The pyramid is coarser than the pixels; most of what is hidden is still found.
    assert!(hidden * 2 > hideable, "{hidden} of {hideable}");
}

/// A bound that reaches into the view is never outside it, and one wholly past
/// a side is always found so: bounds across the view's four edges and its near
/// plane, their points judged in clip space, not by planes.
#[test]
fn a_bound_across_the_views_edge_is_in_view() {
    let Some((device, queue)) = gpu() else {
        eprintln!("skipping: no adapter");
        return;
    };
    let mut r = Random(0x2468_ace1);
    let cases: Vec<Case> = (0..4 * CASES)
        .map(|i| {
            let mut c = case(&mut r, i);
            // Its centre on or beside a side of the view or the near plane.
            let edge = |r: &mut Random| {
                let side = if r.unit() < 0.5 { -1.0 } else { 1.0 };
                side * r.within(0.9, 1.1)
            };
            let depth = if i % 3 == 0 {
                NEAR * r.within(0.2, 3.0)
            } else {
                0.2 * 300.0f32.powf(r.unit())
            };
            let mut ndc = [r.within(-1.0, 1.0), r.within(-1.0, 1.0)];
            if i % 3 != 0 {
                ndc[i % 2] = edge(&mut r);
            }
            // Reversed Z: the depth of a point `depth` ahead (orthographic: `case`).
            let z = if i % 16 == 15 {
                1.0 - depth * 0.01
            } else {
                NEAR / depth
            };
            let at = c.vp.inverse().project_point3(Vec3::new(ndc[0], ndc[1], z));
            let size = depth * 0.003 * 200.0f32.powf(r.unit());
            if c.radius >= 0.0 {
                (c.center, c.radius) = (at, size);
            } else {
                c.half *= size / c.half.x;
                c.growth = c.growth.min(size);
                c.m.w_axis = (at - c.m.transform_vector3(c.center)).extend(1.0);
            }
            c
        })
        .collect();
    let answers = run(
        &device,
        &queue,
        &cases,
        &vec![0.0; (SCREEN[0] * SCREEN[1]) as usize],
    );

    // How many bounds have points on both sides of each plane and are seen, and how many are past it.
    let (mut across, mut past) = ([0; 5], [0; 5]);
    for (i, (c, a)) in cases.iter().zip(&answers).enumerate() {
        let vp = c.vp.as_dmat4();
        let points = points(c, &mut r);
        // How far inside each plane a point is, as a share of its w.
        let inside: Vec<[f64; 5]> = points
            .iter()
            .map(|p| {
                let q = vp * p.extend(1.0);
                [q.w + q.x, q.w - q.x, q.w + q.y, q.w - q.y, q.w - q.z].map(|v| v / q.w.abs())
            })
            .collect();
        let e = 1.0e-3;
        let seen = inside.iter().any(|p| p.iter().all(|&v| v > e));
        assert!(
            !seen || a.outside_view == 0,
            "case {i}: in view, but outside planes {:05b}",
            a.outside_view
        );
        for plane in 0..5 {
            let outer = |p: &[f64; 5]| p[plane] < -e;
            across[plane] += u32::from(seen && inside.iter().any(outer));
            // A box's corners say it all; a round or grown one has more than these points.
            if c.radius < 0.0 && c.growth == 0.0 && inside.iter().all(outer) {
                past[plane] += 1;
                assert!(
                    a.outside_view >> plane & 1 != 0,
                    "case {i}: wholly past plane {plane}, but not outside it"
                );
            }
        }
    }
    println!("across each plane and seen {across:?}, past it {past:?}");
    assert!(
        across.iter().chain(&past).all(|&n| n > 200),
        "{across:?} {past:?}"
    );
}

/// A far strip two pixels wide beside the rectangle, inside the coarse texel that also holds the
/// rectangle's end: the first look cannot hide the box, the finer one does. A strip across it does show it.
#[test]
fn a_gap_beside_the_rectangle_does_not_show_what_is_behind_it() {
    let Some((device, queue)) = gpu() else {
        eprintln!("skipping: no adapter");
        return;
    };
    let [w, h] = SCREEN;
    // Orthographic: a unit is a pixel, depth is z.
    let vp = Mat4::from_cols(
        glam::vec4(2.0 / w as f32, 0.0, 0.0, 0.0),
        glam::vec4(0.0, -2.0 / h as f32, 0.0, 0.0),
        glam::vec4(0.0, 0.0, 1.0, 0.0),
        glam::vec4(-1.0, 1.0, 0.0, 1.0),
    );
    // Pixels 130 ..= 180 across and 10 ..= 60 down: two texels of 32 pixels each way, 128 ..= 191 across.
    let mut c = case(&mut Random(1), 0);
    (c.vp, c.m, c.growth, c.radius) = (vp, Mat4::IDENTITY, 0.0, -1.0);
    (c.center, c.half) = (Vec3::new(155.5, 35.5, 0.2), Vec3::new(25.4, 25.4, 0.01));
    let hidden = |strip: u32| {
        let pixels: Vec<f32> = (0..w * h)
            .map(|p| {
                if (strip..strip + 2).contains(&(p % w)) {
                    0.05
                } else {
                    0.5
                }
            })
            .collect();
        run(&device, &queue, &[c], &pixels)[0].hidden != 0
    };
    assert!(hidden(200), "nothing near it is far");
    assert!(hidden(189), "the gap is beside it");
    assert!(!hidden(155), "the gap is across it");
    assert!(!hidden(180), "the gap is at its last pixel");
}
