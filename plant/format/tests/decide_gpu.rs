//! The WGSL piece decision (`mp_pixel_error`, `mp_thin`, the level loop a cull writes) against the
//! Rust one (`thinning::decide`) on a software adapter, over random pieces, levels, views, ranks
//! and frames. Levels and `across` must agree exactly; a thinning outcome may differ only where the
//! GPU's division rounds a density to the other side of a rank's threshold (counted, bounded).
//! Skipped (it says so) where the machine has no software adapter: it never takes the machine's GPU.

use helio_clade_format::thinning::{
    decide, quantize_exponent, PieceKind, PieceLevel, PlantTuning, Tuning, MAX_BOOSTS, PART_PX,
    THINNING_WGSL, TWIG_CAPS, TWIG_PX,
};
use wgpu::util::DeviceExt;

const CASES: u32 = 20_000;
const LEVELS: usize = 6;
/// Words a case: kind (4), level count, px_per_unit, rank, frame, temporal, tuning index, 2 pad,
/// then LEVELS x (error, triangles, widen).
const CASE_WORDS: usize = 12 + LEVELS * 3;

fn software_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        force_fallback_adapter: true,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

const TUNINGS: [Tuning; 3] = [
    Tuning::DEFAULT,
    Tuning {
        pixel_error: 1.0,
        solid_error_scale: 2.0,
        min_part_px: 0.0,
        max_boost: 1.0,
        min_twig_px: 0.0,
        max_twig_len_px: 0.0,
        max_twig_widen: 1.0,
    },
    Tuning {
        pixel_error: 0.25,
        solid_error_scale: 0.5,
        min_part_px: 4.0,
        max_boost: 4.0,
        min_twig_px: 2.0,
        max_twig_len_px: 64.0,
        max_twig_widen: 4.0,
    },
];

#[test]
fn wgsl_decision_matches_rust() {
    let Some((device, queue)) = software_device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let mut rng = Lcg(7);
    let mut words: Vec<u32> = Vec::with_capacity(CASES as usize * CASE_WORDS);
    let mut cases = Vec::new();
    for _ in 0..CASES {
        let kind_bits = rng.next() % 4;
        let kind = PieceKind {
            radius: 0.01 + rng.unit() * 2.0,
            tube_radius: if kind_bits == 0 {
                0.001 + rng.unit() * 0.03
            } else {
                0.0
            },
            needle: kind_bits == 1,
            solid: kind_bits == 0 || kind_bits == 3,
            foliage: kind_bits == 1 || kind_bits == 2,
            // Half the cases with no per-plant values (the decision before them), half with random
            // ones a cook may write.
            plant: if rng.next().is_multiple_of(2) {
                PlantTuning::NONE
            } else {
                PlantTuning {
                    exponents: [
                        quantize_exponent(0.5 + rng.unit()),
                        quantize_exponent(0.5 + rng.unit()),
                    ],
                    twig_cap: [0.0, TWIG_CAPS[0], TWIG_CAPS[1], TWIG_CAPS[2]]
                        [rng.next() as usize % 4],
                    part_px: [0.0, PART_PX[0], PART_PX[1], PART_PX[2], PART_PX[3]]
                        [rng.next() as usize % 5],
                    twig_px: [0.0, TWIG_PX[0], TWIG_PX[1], TWIG_PX[2]][rng.next() as usize % 4],
                    max_boost: [0.0, MAX_BOOSTS[0], MAX_BOOSTS[1], MAX_BOOSTS[2]]
                        [rng.next() as usize % 4],
                }
            },
        };
        let count = 1 + rng.next() as usize % LEVELS;
        let mut levels = Vec::new();
        let (mut err, mut tris) = (0.0f32, 2000u32);
        for _ in 0..count {
            levels.push(PieceLevel {
                error: err,
                triangles: tris,
                widen: if kind.tube_radius > 0.0 {
                    1.0 + rng.unit()
                } else {
                    1.0
                },
            });
            err += rng.unit() * 0.05;
            tris = (tris / 2).max(1) + rng.next() % 3;
        }
        let px = rng.unit() * rng.unit() * 400.0;
        let (rank, frame, temporal, tuning) = (
            rng.next(),
            rng.next() % 1000,
            rng.next() % 2 == 1,
            rng.next() as usize % TUNINGS.len(),
        );
        words.extend([
            kind.radius.to_bits(),
            kind.tube_radius.to_bits(),
            kind.needle as u32 | (kind.solid as u32) << 1 | (kind.foliage as u32) << 2,
            kind.plant.word(),
        ]);
        words.extend([
            count as u32,
            px.to_bits(),
            rank,
            frame,
            temporal as u32,
            tuning as u32,
            0,
            0,
        ]);
        for l in 0..LEVELS {
            let lv = levels.get(l).copied().unwrap_or(PieceLevel {
                error: 0.0,
                triangles: 0,
                widen: 1.0,
            });
            words.extend([lv.error.to_bits(), lv.triangles, lv.widen.to_bits()]);
        }
        cases.push((kind, levels, px, rank, frame, temporal, tuning));
    }
    let tuning_words: Vec<u32> = TUNINGS
        .iter()
        .flat_map(|t| t.to_gpu().map(f32::to_bits))
        .collect();
    let source = format!(
        "{THINNING_WGSL}
@group(0) @binding(0) var<storage, read> cases: array<u32>;
@group(0) @binding(1) var<storage, read> tunings: array<MpTuning>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if i >= {CASES}u {{ return; }}
    let b = i * {CASE_WORDS}u;
    let kind = MpPieceKind(bitcast<f32>(cases[b]), bitcast<f32>(cases[b + 1u]), cases[b + 2u], cases[b + 3u]);
    let count = cases[b + 4u];
    let px = bitcast<f32>(cases[b + 5u]);
    let t = tunings[cases[b + 9u]];
    let pe = mp_pixel_error(kind, t);
    var level = 0u;
    var best = 0xffffffffu;
    for (var l = 0u; l < count; l++) {{
        let at = b + 12u + l * 3u;
        if bitcast<f32>(cases[at]) * px <= pe && cases[at + 1u] < best {{
            best = cases[at + 1u];
            level = l;
        }}
    }}
    let widen = bitcast<f32>(cases[b + 12u + level * 3u + 2u]);
    let d = mp_thin(kind, widen, px, cases[b + 6u], cases[b + 7u], cases[b + 8u] != 0u, t);
    out[i * 4u] = level;
    out[i * 4u + 1u] = bitcast<u32>(d.scale);
    out[i * 4u + 2u] = bitcast<u32>(d.widen);
    out[i * 4u + 3u] = d.across;
}}"
    );
    let storage = |data: &[u32], label: &str| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &data
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>(),
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let case_buf = storage(&words, "cases");
    let tuning_buf = storage(&tuning_words, "tunings");
    let bytes = (CASES * 16) as u64;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("decide"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: case_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: tuning_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(CASES.div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, bytes);
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("maps"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("polls");
    let data: Vec<u32> = staging
        .slice(..)
        .get_mapped_range()
        .expect("range")
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let (mut flips, mut thinned, mut shaped) = (0u32, 0u32, 0u32);
    for (i, (kind, levels, px, rank, frame, temporal, tuning)) in cases.iter().enumerate() {
        let want = decide(
            levels,
            kind,
            *px,
            *rank,
            temporal.then_some(*frame),
            &TUNINGS[*tuning],
        );
        let got = (
            data[i * 4],
            f32::from_bits(data[i * 4 + 1]),
            f32::from_bits(data[i * 4 + 2]),
            data[i * 4 + 3] != 0,
        );
        assert_eq!(got.0, want.level, "level of case {i}: {kind:?} px {px}");
        assert_eq!(got.3, want.across, "across of case {i}");
        if want.scale < 1.0 || want.widen != levels[want.level as usize].widen {
            thinned += 1;
            shaped += (kind.plant != PlantTuning::NONE) as u32;
        }
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0);
        if (got.1 == 0.0) != (want.scale == 0.0)
            || (want.widen != got.2
                && (got.2 > levels[got.0 as usize].widen)
                    != (want.widen > levels[want.level as usize].widen))
        {
            flips += 1;
            continue;
        }
        assert!(
            close(got.1, want.scale) && close(got.2, want.widen),
            "case {i}: got {got:?}, want {want:?}"
        );
    }
    eprintln!("{CASES} cases, {thinned} thinned, {flips} survival flips at a threshold");
    assert!(
        thinned > CASES / 10,
        "the cases must exercise thinning: {thinned}"
    );
    assert!(
        shaped > CASES / 20,
        "the cases must exercise per-plant values: {shaped}"
    );
    assert!(flips <= CASES / 1000, "{flips} survival flips");
}
