//! The cull's test of a composed cluster on the GPU (`vg_composed_cluster_survives`) against its
//! CPU twin (`helio_vg_format::composed::cluster_survives`), and the rule that matters on the GPU's
//! own arithmetic: a cluster of which `vg_composed_survives` draws a part is never refused. Runs on
//! a software adapter; skipped (it says so) where the machine has none: it never takes its GPU.

use helio_vg_format::composed::{
    cluster_px_per_unit, cluster_survives, dither_flags, part_keep, part_placed, part_survives,
    placement_offset, Columns, ComposedHeader, ComposedPart, TEMPORAL,
};

const CASES: u32 = 8192;
/// Parts of a case's cluster, after its own row.
const PARTS: u32 = 8;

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

/// A case as the shader reads it: 144 bytes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Case {
    m: Columns,
    vp: Columns,
    offset: u32,
    _pad: [u32; 3],
}

struct Rng(u64);

impl Rng {
    fn bits(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.bits() >> 8) as f32 / (1u32 << 24) as f32
    }
    fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

/// The table's rows (a cluster row, then its parts, a case) and the cases: leaves, needles and
/// twigs of unequal sizes, turned, scaled and sheared, near the eye and far from it and from the
/// origin.
fn cases() -> (Vec<ComposedPart>, Vec<Case>) {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut rows, mut cases) = (Vec::new(), Vec::new());
    for i in 0..CASES {
        // `MP_KIND_*`: foliage, foliage and needle, solid tubes.
        let kind = [4u32, 5, 2][i as usize % 3];
        let size = 0.01 + rng.unit() * 0.05;
        // Pieces of close ranks: the neighbours of one among a bundle's.
        let mut pieces: Vec<u32> = (0..256).map(|p| i * 256 + p).collect();
        pieces.sort_by_key(|&p| helio_vg_format::parts::rank_of(p));
        let at = rng.bits() as usize % (256 - PARTS as usize);
        let parts: Vec<ComposedPart> = pieces[at..at + PARTS as usize]
            .iter()
            .map(|&piece| ComposedPart {
                centre: std::array::from_fn(|_| rng.signed() * 0.4),
                radius: size * (0.3 + rng.unit()),
                axis: [0.0, 1.0, 0.0],
                tube_radius: if kind == 2 {
                    size * (0.02 + rng.unit() * 0.1)
                } else {
                    0.0
                },
                piece,
                kind,
                level_widen: 1.0 + rng.unit(),
                exponents: 0,
            })
            .collect();
        rows.push(ComposedPart::cluster(&parts));
        rows.extend(parts);
        let far = [1.0f32, 3000.0][i as usize % 2];
        let turn = rng.unit() * std::f32::consts::TAU;
        let (s, c, k, shear) = (turn.sin(), turn.cos(), 0.5 + rng.unit(), rng.signed() * 0.3);
        let position: [f32; 3] = std::array::from_fn(|_| rng.signed() * far);
        let m = [
            [c * k, 0.0, -s * k, 0.0],
            [shear, k, 0.0, 0.0],
            [s * k, 0.0, c * k, 0.0],
            [position[0], position[1], position[2], 1.0],
        ];
        // A camera looking along an axis in the xz plane at the placement.
        let yaw = rng.unit() * std::f32::consts::TAU;
        let (forward, right) = ([yaw.sin(), yaw.cos()], [yaw.cos(), -yaw.sin()]);
        let distance = 0.3 + rng.unit() * rng.unit() * size * 4000.0;
        let eye = [
            position[0] - forward[0] * distance,
            position[1],
            position[2] - forward[1] * distance,
        ];
        let cot = 1.0 / (0.3 + rng.unit() * 0.4);
        let vp = [
            [cot * 0.6 * right[0], 0.0, 0.0, forward[0]],
            [0.0, cot, 0.0, 0.0],
            [cot * 0.6 * right[1], 0.0, 0.0, forward[1]],
            [
                -cot * 0.6 * (right[0] * eye[0] + right[1] * eye[2]),
                -cot * eye[1],
                0.1,
                -(forward[0] * eye[0] + forward[1] * eye[2]),
            ],
        ];
        cases.push(Case {
            m,
            vp,
            offset: placement_offset(rng.bits()),
            _pad: [0; 3],
        });
    }
    (rows, cases)
}

#[test]
fn the_cluster_test_answers_as_its_cpu_twin_and_never_refuses_a_drawn_part() {
    check(TEMPORAL);
}

/// The same with the dither: the wider set, and each part's keep word.
#[test]
fn the_dithered_cluster_test_and_keep_words_answer_as_their_cpu_twins() {
    check(TEMPORAL | dither_flags(2.5));
}

fn check(flags: u32) {
    let (rows, cases) = cases();
    let header = ComposedHeader {
        tuning: helio_clade_tuning(),
        frame: 77,
        flags,
        ..Default::default()
    };
    let Some((device, queue)) = software_device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let source = format!(
        "{}\n{}
struct Case {{ m: mat4x4<f32>, vp: mat4x4<f32>, offset: u32, pad0: u32, pad1: u32, pad2: u32 }}
@group(0) @binding(0) var<storage, read> vg_composed_parts: VgComposedTable;
@group(0) @binding(1) var<storage, read> cases: array<Case>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if i >= {CASES}u {{ return; }}
    let c = cases[i];
    let r = VgComposedRef(i * {stride}u, c.offset);
    let row = vg_composed_part(r, 0u);
    out[{CASES}u * 6u + i] = vg_composed_keep(r, 1u, c.m, c.vp, 1440.0);
    out[i * 6u] = select(0u, 1u, vg_composed_cluster_survives(r, row, c.m, c.vp, 1440.0));
    var drawn = 0u;
    for (var p = 1u; p < {stride}u; p++) {{
        if vg_composed_survives(r, vg_composed_part(r, p), c.m, c.vp, 1440.0) {{ drawn |= 1u << p; }}
    }}
    out[i * 6u + 1u] = drawn;
    out[i * 6u + 2u] = bitcast<u32>(vg_composed_cluster_px_per_unit(c.m, row, c.vp, 1440.0));
    // Where the first part puts a point.
    let at = vg_composed_place(r, 1u, c.m, c.vp, 1440.0) * vec4<f32>(vg_composed_part(r, 1u).centre + vec3<f32>(0.01, 0.02, 0.03), 1.0);
    for (var k = 0u; k < 3u; k++) {{ out[i * 6u + 3u + k] = bitcast<u32>(at[k]); }}
}}",
        helio_vg_format::WGSL,
        helio_vg_format::composed::wgsl(),
        stride = PARTS + 1,
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("composed twin"),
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
    let upload = |bytes: &[u8]| {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&b, 0, bytes);
        b
    };
    let mut table: Vec<u8> = bytemuck::bytes_of(&header).to_vec();
    table.extend_from_slice(bytemuck::cast_slice(&rows));
    let (table, inputs) = (upload(&table), upload(bytemuck::cast_slice(&cases)));
    // Six words a case, then each case's keep word.
    let size = u64::from(CASES) * 28;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: table.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: inputs.as_entire_binding(),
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
    encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, size);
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

    let (mut kept, mut dropped, mut differ) = (0, 0, 0);
    for (i, case) in cases.iter().enumerate() {
        let rows = &rows[i * (PARTS as usize + 1)..][..PARTS as usize + 1];
        let (survives, drawn, ppu) = (
            data[i * 6] != 0,
            data[i * 6 + 1],
            f32::from_bits(data[i * 6 + 2]),
        );
        assert!(
            survives || drawn == 0,
            "case {i}: the GPU drops a cluster of which it draws a part ({drawn:#b})"
        );
        let want = cluster_px_per_unit(&case.m, &rows[0], &case.vp, 1440.0);
        // Kilometres from the origin the depth is right to some millimetres, which is a larger share
        // of a pixel size the nearer (and larger) it is.
        assert!(
            (ppu - want).abs() <= want * (1.0e-4 + 1.0e-5 * want),
            "case {i}: {ppu} pixels a unit against {want}"
        );
        // The two round apart only where a rank lies on a threshold.
        differ += usize::from(
            survives != cluster_survives(&header, case.offset, &rows[0], &case.m, &case.vp, 1440.0),
        );
        for (p, part) in rows.iter().enumerate().skip(1) {
            differ += usize::from(
                (drawn >> p & 1 != 0)
                    != part_survives(&header, case.offset, part, &case.m, &case.vp, 1440.0),
            );
        }
        if let Some(l) = part_placed(&header, case.offset, &rows[1], &case.m, &case.vp, 1440.0)
            .filter(|_| drawn & 2 != 0)
        {
            let p: [f32; 3] = std::array::from_fn(|k| rows[1].centre[k] + [0.01, 0.02, 0.03][k]);
            for k in 0..3 {
                let (got, want) = (
                    f32::from_bits(data[i * 6 + 3 + k]),
                    l[k][0] * p[0] + l[k][1] * p[1] + l[k][2] * p[2] + l[k][3],
                );
                // An enlargement follows the pixel size, which is right to a share of itself (above).
                assert!(
                    (got - want).abs() <= 2.0e-3,
                    "case {i}: a part's point at {got}, the CPU says {want}"
                );
            }
        }
        let (keep, want_keep) = (
            data[CASES as usize * 6 + i],
            part_keep(&header, case.offset, &rows[1], &case.m, &case.vp, 1440.0),
        );
        // The level follows the pixel size, right to a share of itself; the key is exact.
        let level = |k: u32| {
            if k == u32::MAX {
                32768
            } else {
                (k & 0xffff) as i32
            }
        };
        assert!(
            (level(keep) - level(want_keep)).abs() <= 64,
            "case {i}: keeps {keep:#x}, the CPU says {want_keep:#x}"
        );
        assert!(
            keep == u32::MAX || want_keep == u32::MAX || keep >> 16 == want_keep >> 16,
            "case {i}"
        );
        kept += usize::from(survives);
        dropped += usize::from(!survives);
    }
    // The wider set drops fewer clusters.
    assert!(
        kept > 500 && (flags != TEMPORAL || dropped > 500),
        "{kept} kept, {dropped} dropped"
    );
    assert!(differ <= 32, "{differ} answers differ from the CPU's");
}

/// The default settings (`helio_clade_format::thinning::Tuning::DEFAULT`) as the header holds them.
fn helio_clade_tuning() -> [f32; 8] {
    [0.5, 1.0, 2.0, 3.0, 1.0, 32.0, 16.0, 0.0]
}
