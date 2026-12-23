//! The indirect light a layer takes (`surroundings_probes.wgsl`, over GI's own
//! reading of its probes) on a device (skipped without one): under a roof,
//! where the probes are dark, a card is dark; in the open, where they hold the
//! sky, it is lit as it is without them; past their reach, without global
//! illumination and with the setting off it takes the open sky, exactly. Runs
//! on a software adapter only: it never takes the machine's GPU.

use glam::DVec3;
use helio_frame_api::lighting::sky;
use helio_gi_api::{Clipmap, GpuFrame, DEFAULT_FINEST_SPACING, PROBES, PROBE_WORDS};
use wgpu::util::DeviceExt;

/// The open sky's ambient over a surface facing up.
const SKY: f32 = 1.0;
/// Readings a run stores.
const READINGS: u64 = 3;

const KERNEL: &str = r#"
//!use frame_sky
//!use sky_table
//!use surface_ambient
struct Globals { point: vec4<f32>, bounced_light: u32 }
@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(2) var<uniform> sky_table: array<vec4<f32>, SKY_TABLE_VEC4S>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn main() {
    let s = transparent_surroundings(globals.point.xyz, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(globals.point.w));
    out[0] = vec4<f32>(s.light, 0.0);
    out[1] = vec4<f32>(s.share, 0.0);
    out[2] = vec4<f32>(s.excess, 0.0);
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: true,
                ..Default::default()
            })
            .await
            .ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

/// The program's text from `from` to the end of the item that starts there.
fn item(from: &str) -> String {
    let program = helio_pass_transparent::TRANSPARENT_PROGRAM.replace("\r\n", "\n");
    let start = program.find(from).expect("the program has it");
    let end = program[start..].find("\n}\n").expect("it ends") + start + 3;
    program[start..end].to_string()
}

/// Every probe's record: light `radiance` from all sides, its rays reaching
/// `reach` metres.
fn probes(radiance: f32, reach: f32) -> Vec<u32> {
    let half = |a: f32, b: f32| u32::from(half_bits(a)) | (u32::from(half_bits(b)) << 16);
    // The constant harmonic's basis (`gi_sh_basis`).
    let l0 = radiance / 0.282095;
    let mut record = vec![0u32; PROBE_WORDS as usize];
    record[0] = half(l0, l0);
    record[1] = half(l0, 0.0);
    // Active, updated once.
    record[6] = 1 | (1 << 8);
    record[8..].fill(half(reach, reach * reach));
    record.repeat(PROBES as usize)
}

/// `value` (0, or a normal half float) as a half float, rounded down.
fn half_bits(value: f32) -> u16 {
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let exponent = (bits >> 23) as i32 - 127 + 15;
    assert!((1..31).contains(&exponent), "{value} is no normal half");
    ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

/// The light, the sky's share and the excess (red) at `x` metres from the eye.
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    records: &[u32],
    x: f32,
    bounced_light: bool,
) -> [f32; 3] {
    let uniform = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    let mut globals = [0u32; 8];
    globals[0] = x.to_bits();
    globals[3] = SKY.to_bits();
    globals[4] = u32::from(bounced_light);
    let globals = uniform(bytemuck::cast_slice(&globals));
    // No atmosphere: the ambient hemisphere, whose top is `SKY`.
    let sky_frame = uniform(&vec![0; sky::SKY_FRAME_BYTES as usize]);
    let sky_table = uniform(&vec![0; sky::SKY_TABLE_BYTES as usize]);
    let mut frame: GpuFrame = bytemuck::Zeroable::zeroed();
    frame.levels = Clipmap::around(DVec3::ZERO, DEFAULT_FINEST_SPACING).levels(DVec3::ZERO);
    let frame = uniform(bytemuck::bytes_of(&frame));
    let records = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(records),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = READINGS * 16;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let bound = [
        (0, &globals),
        (1, &sky_frame),
        (2, &sky_table),
        (3, &out),
        (18, &frame),
        (19, &records),
    ]
    .map(|(binding, buffer)| wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &bound,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    let v: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
    [v[0][0], v[1][0], v[2][0]]
}

#[test]
fn a_card_under_a_roof_is_dark_and_one_in_the_open_keeps_the_sky() {
    let Some((device, queue)) = device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let source = [
        KERNEL,
        &item("struct Surroundings {"),
        &item("fn transparent_open_sky("),
        include_str!("../shaders/surroundings_probes.wgsl"),
    ]
    .join("\n");
    let source = helio_core::shader::resolve_with(
        &source,
        &[
            sky::SKY_SNIPPET,
            sky::SKY_TABLE_SNIPPET,
            sky::SURFACE_AMBIENT_SNIPPET,
            helio_gi_api::GI_COMMON_SNIPPET,
            helio_gi_api::GI_SAMPLE_SNIPPET,
        ],
    )
    .into_owned();
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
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
    let run = |records: &[u32], x, on| run(&device, &queue, &pipeline, records, x, on);
    let open_sky = run(&[0], 0.0, true);
    assert!(
        (open_sky[0] - SKY).abs() < 1.0e-6 && open_sky[1..] == [1.0, 0.0],
        "no global illumination: the open sky, {open_sky:?}"
    );
    let dark = probes(0.0, 100.0);

    assert_eq!(run(&dark, 0.0, true), [0.0; 3], "under a roof: dark");
    assert_eq!(
        run(&probes(0.0, 0.01), 0.0, true),
        [0.0; 3],
        "hidden from every probe: their light, not the open sky's"
    );
    for (got, want) in run(&probes(SKY, 100.0), 0.0, true).iter().zip(open_sky) {
        assert!(
            (got - want).abs() < 2.0e-3,
            "in the open: {got}, the sky gives {want}"
        );
    }
    let lit = run(&probes(3.0, 100.0), 0.0, true);
    assert!(
        (lit[0] - 3.0).abs() < 5.0e-3 && lit[1] == 1.0 && (lit[2] - 2.0).abs() < 5.0e-3,
        "by a sunlit wall: more than the sky, {lit:?}"
    );
    assert_eq!(run(&dark, 10_000.0, true), open_sky, "past the probes");
    assert_eq!(run(&dark, 0.0, false), open_sky, "the setting off");
}
