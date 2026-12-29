//! The draws the impostor G-buffer makes for the view and the coverage threshold
//! (`impostor_stratified`, the meshes api's `impostor_view_mapping.wgsl`), run on a software adapter:
//! every pixel's draws over a few frames cover 0..1 evenly, they still do over the frames whose camera
//! jitter lands in one part of the pixel, the two draws differ, and neighbouring pixels do not draw
//! alike. Taken from the shader's own source, so the test cannot drift from what is drawn.

const SOURCE: &str = include_str!("../../../api/src/shaders/impostor_view_mapping.wgsl");
const SIZE: u32 = 32;
const FRAMES: u32 = 16;

fn software() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        force_fallback_adapter: true,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok();
    let device = adapter.and_then(|adapter| {
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()
    });
    if device.is_none() {
        // Straight to stderr: the harness keeps `eprintln!` of a passing test back.
        let _ = std::io::Write::write_all(
            &mut std::io::stderr(),
            b"SKIPPED, not verified: no software adapter\n",
        );
    }
    device
}

/// `impostor_stratified` as the shader file has it, with the steps it takes.
fn the_function() -> &'static str {
    let from = SOURCE
        .find("const IMPOSTOR_DRAW_STEP")
        .expect("the steps exist");
    assert!(
        SOURCE[from..].contains("fn impostor_stratified"),
        "the function follows its steps"
    );
    let rest = &SOURCE[from..];
    let end = rest.find("\n}").expect("it ends") + 2;
    &rest[..end]
}

/// Every pixel of a SIZE x SIZE patch for `frames` frames: x and y of the draw, `frames` pairs a pixel.
fn draws(device: &wgpu::Device, queue: &wgpu::Queue, frames: u32) -> Vec<[f32; 2]> {
    let source = format!(
        "{}\n@group(0) @binding(0) var<storage, read_write> out: array<vec2<f32>>;
         @compute @workgroup_size(8, 8)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
             for (var frame = 0u; frame < {frames}u; frame++) {{
                 out[(id.y * {SIZE}u + id.x) * {frames}u + frame] = impostor_stratified(id.xy, frame, 7u);
             }}
         }}",
        the_function()
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("stratified"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bytes = u64::from(SIZE * SIZE * frames) * 8;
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
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(SIZE / 8, SIZE / 8, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, bytes);
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("maps"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("polls");
    let data = staging.slice(..).get_mapped_range().expect("range");
    let floats: &[f32] = bytemuck::cast_slice(&data);
    floats.chunks(2).map(|c| [c[0], c[1]]).collect()
}

#[test]
fn a_pixels_draws_cover_the_range_evenly_over_a_few_frames() {
    let Some((device, queue)) = software() else {
        return;
    };
    let all = draws(&device, &queue, FRAMES);
    let mut worst = 0.0f32;
    let mut mean = [0.0f32; 2];
    for pixel in all.chunks(FRAMES as usize) {
        for channel in 0..2 {
            let below = pixel.iter().filter(|d| d[channel] < 0.5).count() as f32 / FRAMES as f32;
            worst = worst.max((below - 0.5).abs());
            mean[channel] += pixel.iter().map(|d| d[channel]).sum::<f32>();
        }
    }
    assert!(
        all.iter().all(|d| d.iter().all(|v| (0.0..1.0).contains(v))),
        "draws stay in 0..1"
    );
    // Sixteen steps of a golden-ratio sequence leave at most a few draws' error on a half.
    assert!(
        worst <= 0.125 + 1e-3,
        "a pixel's draws are lopsided: {worst}"
    );
    let n = all.len() as f32;
    assert!(
        (mean[0] / n - 0.5).abs() < 0.02 && (mean[1] / n - 0.5).abs() < 0.02,
        "{mean:?}"
    );
}

/// A temporal upscaler builds an output pixel from the frames whose jitter puts a sample near it. Draws that step
/// with the jitter are nearly one number over those frames, and the pixel settles on it as grain: over them, the
/// draws must do no worse than chance would, at every render scale.
#[test]
fn a_pixels_draws_stay_even_over_the_frames_whose_jitter_lands_in_one_place() {
    const LONG: u32 = 128;
    let Some((device, queue)) = software() else {
        return;
    };
    let all = draws(&device, &queue, LONG);
    for scale in [0.5f32, 0.75, 1.0] {
        // The resolve's kernel in render pixels: `tsr.filter_sigma`, 0.4 of an output pixel.
        let sigma = 0.4 * scale;
        let (mut error, mut chance) = (0.0f32, 0.0f32);
        for (i, pixel) in all.chunks(LONG as usize).enumerate() {
            // Each pixel of the patch stands for another place an output pixel can have within a render pixel.
            let place =
                [i as u32 % SIZE, i as u32 / SIZE].map(|v| (v as f32 + 0.5) / SIZE as f32 - 0.5);
            let (mut sum, mut squares, mut below) = (0.0f32, 0.0f32, [0.0f32; 2]);
            for (frame, draw) in pixel.iter().enumerate() {
                let jitter = helio_core::temporal::r1_r2_jitter(frame as u64);
                // The nearest sample: samples stand a render pixel apart.
                let off = [place[0] + jitter[0], place[1] - jitter[1]].map(|d| d - d.round());
                let weight = (-0.5 * (off[0] * off[0] + off[1] * off[1]) / (sigma * sigma)).exp();
                sum += weight;
                squares += weight * weight;
                for channel in 0..2 {
                    below[channel] += if draw[channel] < 0.5 { weight } else { 0.0 };
                }
            }
            error += below.iter().map(|b| (b / sum - 0.5).powi(2)).sum::<f32>() / 2.0;
            // The variance of the same weighted share for independent draws.
            chance += 0.25 * squares / (sum * sum);
        }
        assert!(
            error < chance,
            "render scale {scale}: error {} where chance gives {}",
            error.sqrt() / SIZE as f32,
            chance.sqrt() / SIZE as f32
        );
    }
}

#[test]
fn the_two_draws_and_neighbouring_pixels_differ() {
    let Some((device, queue)) = software() else {
        return;
    };
    let all = draws(&device, &queue, FRAMES);
    let at = |x: u32, y: u32, frame: u32| all[((y * SIZE + x) * FRAMES + frame) as usize];
    // In the first frame, over the patch, x and y are not the same number and a pixel is not its
    // neighbour: no flat or striped patch of one value.
    let mut same_channels = 0;
    let mut same_neighbours = 0;
    for y in 0..SIZE - 1 {
        for x in 0..SIZE - 1 {
            let d = at(x, y, 0);
            if (d[0] - d[1]).abs() < 0.01 {
                same_channels += 1;
            }
            if (d[0] - at(x + 1, y, 0)[0]).abs() < 0.01 || (d[0] - at(x, y + 1, 0)[0]).abs() < 0.01
            {
                same_neighbours += 1;
            }
        }
    }
    let total = (SIZE - 1) * (SIZE - 1);
    assert!(
        same_channels * 10 < total,
        "the two draws agree at {same_channels} of {total} pixels"
    );
    assert!(
        same_neighbours * 5 < total,
        "neighbours agree at {same_neighbours} of {total} pixels"
    );
}
