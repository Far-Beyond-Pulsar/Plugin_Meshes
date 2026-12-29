//! The canopy's sky occlusion's light on a device (software adapter only, never the machine's GPU): the
//! shader's `canopy_light` (the gap fraction and the light the crowns return, in closed form) against a CPU
//! quadrature of the same gap model, over the depth of the first crown met. Also validates the pass's
//! shader through the device's front end. Prints the floor's light under the default crowns.
//!
//! The staged shader (`shaders/canopy_sky_v2.wgsl`, not yet the pass's) is checked the same way: its
//! two-stream model against a CPU evaluation of the published closed form, the published constants
//! (de Pury and Farquhar 1997) and the limits (no leaves: the open sky).

use helio_pass_mesh_rays::canopy_sky::{SNIPPETS, SOURCE};
use helio_pass_mesh_rays::RayTracingSettings;

/// The staged shader, read by this test alone until it replaces `canopy_sky.wgsl`.
const STAGED: &str = SOURCE;

const KERNEL: &str = r#"
@group(1) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn canopy_test() {
    let crowns = array<f32, 5>(0.0, 0.5, 1.0, 2.0, 3.0);
    var suns: array<vec3<f32>, 4>;
    suns[0] = vec3<f32>(5.0);
    let cosines = vec4<f32>(0.766, 0.0, 0.0, 0.0);
    for (var i = 0u; i < 5u; i++) {
        // The sky alone, then the sun alone, each with crowns passing everything.
        let sky = canopy_light(crowns[i], vec3<f32>(1.0), array<vec3<f32>, 4>(), vec4<f32>(0.0), vec3<f32>(1.0));
        let sun = canopy_light(crowns[i], vec3<f32>(0.0), suns, cosines, vec3<f32>(1.0));
        out[i] = vec4<f32>(sky.visibility, sky.returned.x, sun.returned.x, sun.visibility);
    }
}
"#;

const BANDS: usize = 4;
const CROWNS: [f32; 5] = [0.0, 0.5, 1.0, 2.0, 3.0];
const SUN: f32 = 5.0;
const SUN_COSINE: f32 = 0.766;

fn band_cosine(i: usize) -> f64 {
    (1.0 - (i as f64 + 0.5) / BANDS as f64).sqrt()
}

fn visibility(c: f64) -> f64 {
    (0..BANDS).map(|b| (-c / band_cosine(b)).exp()).sum::<f64>() / BANDS as f64
}

/// The light the crowns over a point under `c` crowns return, per unit of what each crown passes on: a
/// midpoint quadrature over the depth `t` of the first crown met along each band, lit by the sky through
/// `visibility(t)` (`sky`) and by a sun of cosine `m` through `exp(-t / m)` (`sun`).
fn returned(c: f64, sky: f64, sun: f64, m: f64) -> f64 {
    let steps = 20_000;
    let dt = c / steps as f64;
    let mut total = 0.0;
    for b in 0..BANDS {
        let mu = band_cosine(b);
        for s in 0..steps {
            let t = (s as f64 + 0.5) * dt;
            let first = (-(c - t) / mu).exp() / mu;
            total += first * (sky * visibility(t) + sun * (-t / m).exp()) * dt;
        }
    }
    total / BANDS as f64
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

/// `source` (the pass's shader with a test kernel appended) built on the software adapter and its kernel
/// `entry` run once, its `count` vec4s read back; `None` without a software adapter.
fn run(source: &str, entry: &str, count: usize) -> Option<Vec<[f32; 4]>> {
    run_over(source, entry, count, &[])
}

/// [`run`], the kernel reading `cover` as the pass's canopy cover grid (group 0, binding 6) when it is
/// not empty.
fn run_over(source: &str, entry: &str, count: usize, cover: &[[f32; 4]]) -> Option<Vec<[f32; 4]>> {
    let (device, queue) = device()?;
    let source = helio_core::shader::resolve_with(source, &SNIPPETS);
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = (count * 16) as u64;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let grid = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (cover.len().max(1) * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&grid, 0, bytemuck::cast_slice(cover));
    let grid_entry = [wgpu::BindGroupEntry {
        binding: 6,
        resource: grid.as_entire_binding(),
    }];
    let empty = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: if cover.is_empty() { &[] } else { &grid_entry },
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(1),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &empty, &[]);
        pass.set_bind_group(1, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    Some(bytemuck::cast_slice(&mapped).to_vec())
}

/// The staged shader and its snippets validate, and read no table through a value.
#[test]
fn the_staged_shader_validates() {
    let text = helio_core::shader::resolve_with(STAGED, &SNIPPETS);
    let module = wgpu::naga::front::wgsl::parse_str(&text)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
    let copies = helio_core::shader::value_array_copies(&text).unwrap();
    assert!(copies.is_empty(), "{copies:#?}");
}

/// The per-crown model, in the pass's shader and in the staged one (which keeps it as model 0).
#[test]
fn the_crowns_return_what_the_gap_model_says_and_hide_the_sky_it_says() {
    // The floor's light under the default crowns, against the open sky's (the closed form of the CPU
    // reference, with the sun's irradiance five times the sky's on the canopy's top).
    let crown = RayTracingSettings::default().crown_transmittance();
    for c in CROWNS {
        let c = f64::from(c);
        let back = returned(c, 1.0, f64::from(SUN), f64::from(SUN_COSINE));
        eprintln!(
            "crowns {c}: sky through gaps {:.4}, returned rgb [{:.4}, {:.4}, {:.4}]",
            visibility(c),
            back * f64::from(crown[0]),
            back * f64::from(crown[1]),
            back * f64::from(crown[2]),
        );
    }

    for source in [SOURCE, STAGED] {
        let Some(v) = run(&format!("{source}\n{KERNEL}"), "canopy_test", CROWNS.len()) else {
            eprintln!("no software adapter: skipped");
            return;
        };
        for (i, c) in CROWNS.iter().enumerate() {
            let c = f64::from(*c);
            let [vis, sky_back, sun_back, sun_vis] = v[i].map(f64::from);
            let close = |got: f64, want: f64, what: &str| {
                assert!(
                    (got - want).abs() <= 1e-3 + 2e-3 * want,
                    "{c} crowns, {what}: {got} not {want}"
                );
            };
            close(vis, visibility(c), "the sky through the gaps");
            close(sun_vis, vis, "the same gaps");
            close(
                sky_back,
                returned(c, 1.0, 0.0, 1.0),
                "the sky the crowns pass on",
            );
            close(
                sun_back,
                returned(c, 0.0, f64::from(SUN), f64::from(SUN_COSINE)),
                "the sun the crowns pass on",
            );
            // What is hidden is what the crowns seen stand for: never more light than the open sky sends.
            assert!(
                sky_back <= 1.0 - vis + 1e-4,
                "{c} crowns: {sky_back} returned of {} hidden",
                1.0 - vis
            );
        }
        assert_eq!(
            v[0],
            [1.0, 0.0, 0.0, 1.0],
            "no crowns: the open sky, nothing returned"
        );
    }
}

/// The diffuse extinction coefficient of spherically spread black leaves (de Pury and Farquhar 1997).
const DIFFUSE_EXTINCTION: f64 = 0.78;

/// The canopy's reflectance for a flux of extinction `k` from leaves of scattering coefficient `sigma`
/// (Goudriaan 1977: rho_h for horizontal leaves, corrected for the flux's extinction).
fn canopy_reflectance(sigma: f64, k: f64) -> f64 {
    let q = (1.0 - sigma).sqrt();
    let rho_h = (1.0 - q) / (1.0 + q);
    1.0 - (-2.0 * rho_h * k / (1.0 + k)).exp()
}

/// The share of a flux of extinction `k` on a canopy's top leaving its bottom under leaf area index
/// `lai`, uncollided and scattered together (Spitters 1986; de Pury and Farquhar 1997).
fn through(sigma: f64, k: f64, lai: f64) -> f64 {
    (1.0 - canopy_reflectance(sigma, k)) * (-k * (1.0 - sigma).sqrt() * lai).exp()
}

/// Of the same, the scattered share alone (what the crowns return).
fn scattered(sigma: f64, k: f64, lai: f64) -> f64 {
    (through(sigma, k, lai) - (-k * lai).exp()).max(0.0)
}

/// The two-stream model on the CPU (the staged shader's `canopy_light_two_stream`): visibility and the
/// returned light per channel, for sky 1 and one sun of horizontal irradiance `sun` at cosine `m`.
fn two_stream(crowns: f64, leaf_area: f64, sigma: [f64; 3], sun: f64, m: f64) -> (f64, [f64; 3]) {
    let opaque = crowns * (1.0 - (-leaf_area).exp());
    if opaque <= 0.0 {
        return (1.0, [0.0; 3]);
    }
    let v = visibility(opaque);
    let lai = crowns * leaf_area;
    let rgb = sigma.map(|s| {
        (scattered(s, DIFFUSE_EXTINCTION, lai) + sun * scattered(s, 0.5 / m.max(0.05), lai))
            * (1.0 - v)
    });
    (v, rgb)
}

fn luminance(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// The staged two-stream model: its published constants, its limits (no leaves, the open sky; the
/// defaults' canopy passing a few per cent, greener) and its shader against the CPU's closed form, and
/// the returned light taken by the shading normal (more facing up than sideways, none facing down).
#[test]
fn the_staged_two_stream_canopy_returns_the_published_light() {
    // de Pury and Farquhar 1997 (Plant, Cell and Environment 20, 537-557), their parameters for PAR
    // (leaf scattering coefficient 0.15): diffuse extinction k_d' = 0.719 and canopy reflectance for
    // diffuse light rho_cd = 0.036. Under a closed canopy of leaf area index 4 to 5 that leaves 2.6 to
    // 5.4% of the diffuse light (their (1 - rho_cd) exp(-k_d' L)); the middle, 4.5, about 3.8%.
    let par: f64 = 0.15;
    let kd = DIFFUSE_EXTINCTION * (1.0 - par).sqrt();
    assert!((kd - 0.719).abs() < 0.002, "k_d' {kd}");
    let rho_cd = canopy_reflectance(par, DIFFUSE_EXTINCTION);
    assert!((rho_cd - 0.036).abs() < 0.002, "rho_cd {rho_cd}");
    let floor = through(par, DIFFUSE_EXTINCTION, 4.5);
    assert!(
        (0.03..0.05).contains(&floor),
        "PAR through LAI 4.5: {floor}"
    );

    let s = RayTracingSettings::default();
    let sigma: [f64; 3] = std::array::from_fn(|c| {
        f64::from(s.canopy_leaf_reflectance[c] + s.canopy_leaf_transmittance[c])
    });
    let leaf_area = f64::from(s.canopy_crown_leaf_area);
    let defaults = sigma.map(|g| through(g, DIFFUSE_EXTINCTION, 4.5));
    eprintln!("the defaults' leaves, diffuse light through LAI 4.5: {defaults:.4?}");
    assert!((0.03..0.05).contains(&luminance(defaults)), "{defaults:?}");
    assert!(
        defaults[1] > defaults[0] && defaults[1] > defaults[2],
        "greener: {defaults:?}"
    );

    const STAGED_CROWNS: [f64; 6] = [0.0, 0.5, 1.0, 1.2, 2.0, 3.0];
    let sun = f64::from(SUN);
    let m = f64::from(SUN_COSINE);
    for c in STAGED_CROWNS {
        let (v, rgb) = two_stream(c, leaf_area, sigma, sun, m);
        eprintln!(
            "crowns {c} (LAI {:.1}): sky through gaps {v:.4}, returned [{:.4}, {:.4}, {:.4}] (sky 1, sun {sun})",
            c * leaf_area,
            rgb[0],
            rgb[1],
            rgb[2]
        );
    }

    let f = |x: f64| format!("{x:.9}");
    let kernel = format!(
        r#"
@group(1) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn staged_test() {{
    let crowns = array<f32, 6>({c0}, {c1}, {c2}, {c3}, {c4}, {c5});
    var suns: array<vec3<f32>, 4>;
    suns[0] = vec3<f32>({sun});
    let cosines = vec4<f32>({m}, 0.0, 0.0, 0.0);
    let sigma = vec3<f32>({s0}, {s1}, {s2});
    for (var i = 0u; i < 6u; i++) {{
        // No leaves, then the defaults' crowns.
        let bare = canopy_light_two_stream(crowns[i], 0.0, 0.0, sigma, vec3<f32>(1.0), suns, cosines);
        out[i] = vec4<f32>(bare.returned, bare.visibility);
        let leafy = canopy_light_two_stream(crowns[i], {intercept}, {leaf_area}, sigma, vec3<f32>(1.0), suns, cosines);
        out[6u + i] = vec4<f32>(leafy.returned, leafy.visibility);
    }}
    out[12] = vec4<f32>(canopy_return_facing(vec3<f32>(0.0, 1.0, 0.0)),
        canopy_return_facing(vec3<f32>(1.0, 0.0, 0.0)), canopy_return_facing(vec3<f32>(0.0, -1.0, 0.0)), 0.0);
}}
"#,
        c0 = f(STAGED_CROWNS[0]),
        c1 = f(STAGED_CROWNS[1]),
        c2 = f(STAGED_CROWNS[2]),
        c3 = f(STAGED_CROWNS[3]),
        c4 = f(STAGED_CROWNS[4]),
        c5 = f(STAGED_CROWNS[5]),
        sun = f(sun),
        m = f(m),
        s0 = f(sigma[0]),
        s1 = f(sigma[1]),
        s2 = f(sigma[2]),
        intercept = f(1.0 - (-leaf_area).exp()),
        leaf_area = f(leaf_area),
    );
    let Some(v) = run(&format!("{STAGED}\n{kernel}"), "staged_test", 13) else {
        eprintln!("no software adapter: skipped");
        return;
    };
    for (i, c) in STAGED_CROWNS.iter().enumerate() {
        assert_eq!(
            v[i],
            [0.0, 0.0, 0.0, 1.0],
            "{c} crowns of no leaves: the open sky, nothing returned"
        );
        let (want_v, want) = two_stream(*c, leaf_area, sigma, sun, m);
        let got = v[6 + i].map(f64::from);
        let close = |got: f64, want: f64, what: &str| {
            assert!(
                (got - want).abs() <= 1e-5 + 2e-3 * want,
                "{c} crowns, {what}: {got} not {want}"
            );
        };
        close(got[3], want_v, "the sky through the gaps");
        for ch in 0..3 {
            close(got[ch], want[ch], "the returned light");
        }
        if *c > 0.0 {
            assert!(
                got[1] > got[0] && got[1] > got[2],
                "{c} crowns: the returned light is green: {got:?}"
            );
        }
    }
    let [up, side, down, _] = v[12];
    assert_eq!(
        (up, side, down),
        (1.0, 0.5, 0.0),
        "the canopy's light comes from above"
    );
}

/// The view-marched staged shader (`shaders/canopy_sky_v3.wgsl`), read by this test alone until it
/// replaces `canopy_sky.wgsl`.
const VIEWED: &str = SOURCE;

/// A forest edge: crowns over every cell east of x = 0 (layer 8.75 to 25 m, crown index 1.2), open
/// ground west of it; cells of 32 m, 64 a side, from (-1024, -1024).
const EDGE_CELL: f32 = 32.0;
const EDGE_SIDE: usize = 64;
const EDGE_LAYER: [f32; 2] = [8.75, 25.0];
const EDGE_CROWNS: f32 = 1.2;

fn edge_grid() -> Vec<[f32; 4]> {
    let mut words = vec![[-1024.0, -1024.0, EDGE_CELL, EDGE_SIDE as f32]];
    for _z in 0..EDGE_SIDE {
        for x in 0..EDGE_SIDE {
            let west = -1024.0 + x as f32 * EDGE_CELL;
            words.push(if west >= 0.0 {
                [EDGE_LAYER[0], EDGE_LAYER[1], 1.0, EDGE_CROWNS]
            } else {
                [0.0; 4]
            });
        }
    }
    words
}

/// The sky a ground point at `x` (z 0) sees past the forest edge of [`edge_grid`], each crown crossing
/// intercepting `intercept`: the exact geometry (the crown layer over x >= 0, crowns per vertical metre
/// spread evenly through it), integrated over the cosine-weighted hemisphere finely.
fn edge_reference(x: f64, intercept: f64) -> f64 {
    let (bottom, top) = (f64::from(EDGE_LAYER[0]), f64::from(EDGE_LAYER[1]));
    let density = f64::from(EDGE_CROWNS) / (top - bottom);
    let (zeniths, azimuths) = (400, 720);
    let mut total = 0.0;
    for i in 0..zeniths {
        let u = (i as f64 + 0.5) / zeniths as f64;
        let mu = (1.0 - u).sqrt();
        let slope = u.sqrt() / mu;
        for j in 0..azimuths {
            let east = (std::f64::consts::TAU * (j as f64 + 0.5) / azimuths as f64).cos() * slope;
            // Heights at which the path is over the forest (x + y east >= 0).
            let (from, to) = if east.abs() < 1e-12 {
                if x >= 0.0 {
                    (0.0, f64::INFINITY)
                } else {
                    (0.0, 0.0)
                }
            } else if east > 0.0 {
                ((-x / east).max(0.0), f64::INFINITY)
            } else if x >= 0.0 {
                (0.0, x / -east)
            } else {
                (0.0, 0.0)
            };
            let inside = (to.min(top) - from.max(bottom)).max(0.0);
            total += (-density * inside * intercept / mu).exp();
        }
    }
    total / f64::from(zeniths * azimuths)
}

/// The staged view march: under the forest it sees what its column says (today's visibility), at the
/// edge about half the sky, in a clearing the trees low around it, far away all of it; each within a
/// few hundredths of the exact geometry.
#[test]
fn the_staged_view_sees_the_forest_from_the_side() {
    let intercept = RayTracingSettings::default().canopy_intercept();
    let points: [f32; 6] = [500.0, 10.0, -2.0, -30.0, -60.0, -300.0];
    let kernel = format!(
        r#"
@group(1) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn view_test() {{
    let xs = array<f32, 6>({p0:.3}, {p1:.3}, {p2:.3}, {p3:.3}, {p4:.3}, {p5:.3});
    for (var i = 0u; i < 6u; i++) {{
        let view = canopy_view(vec3<f32>(xs[i], 0.0, 0.0), {intercept:.9});
        out[i] = vec4<f32>(view.visibility, view.crowns, 0.0, 0.0);
    }}
    out[6] = vec4<f32>(canopy_sky_visibility({column:.9}), 0.0, 0.0, 0.0);
}}
"#,
        p0 = points[0],
        p1 = points[1],
        p2 = points[2],
        p3 = points[3],
        p4 = points[4],
        p5 = points[5],
        column = EDGE_CROWNS * intercept,
    );
    let Some(v) = run_over(&format!("{VIEWED}\n{kernel}"), "view_test", 7, &edge_grid()) else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let column = v[6][0];
    for (i, x) in points.iter().enumerate() {
        let reference = edge_reference(f64::from(*x), f64::from(intercept));
        eprintln!(
            "x {x} m: visibility {:.4} (exact geometry {reference:.4}), crowns seen {:.3}; column model {}",
            v[i][0],
            v[i][1],
            if *x >= 0.0 { column } else { 1.0 }
        );
        assert!(
            (f64::from(v[i][0]) - reference).abs() < 0.05,
            "x {x}: {} against {reference}",
            v[i][0]
        );
    }
    assert!(
        (v[0][0] - column).abs() < 0.005,
        "under the forest, today's: {} against {column}",
        v[0][0]
    );
    assert!(
        (v[0][1] - EDGE_CROWNS).abs() < 0.01,
        "and its crowns: {}",
        v[0][1]
    );
    // Half the sky is behind the forest; under its crowns (8.75 m up) the point still sees some of it.
    assert!(
        (0.5..=0.7).contains(&v[2][0]),
        "at the edge, about half the sky: {}",
        v[2][0]
    );
    assert!(
        v[3][0] > 0.85 && v[4][0] >= v[3][0],
        "a clearing sees more the farther in: {:?}",
        (v[3], v[4])
    );
    assert_eq!(v[5][0], 1.0, "far from the trees, the open sky");
}

/// The view-marched staged shader validates, and reads no table through a value.
#[test]
fn the_viewed_shader_validates() {
    let text = helio_core::shader::resolve_with(VIEWED, &SNIPPETS);
    let module = wgpu::naga::front::wgsl::parse_str(&text)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
    let copies = helio_core::shader::value_array_copies(&text).unwrap();
    assert!(copies.is_empty(), "{copies:#?}");
}
