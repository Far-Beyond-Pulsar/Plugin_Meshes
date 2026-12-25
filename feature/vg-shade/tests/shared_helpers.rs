//! The helpers the resolve and the shade share (`shaders/vg_common.wgsl`), run
//! on the GPU against their CPU twins: the order of the shade's points at sizes
//! that are not whole tiles (a wrong inverse shades a pixel twice and another
//! never), and the barycentrics a pixel is shaded at. Skips (passes) when
//! no adapter is available.

mod common;

use common::*;
use helio_pass_vg_shade::{cpu_ref, shader_source, shared_decode};
use wgpu::util::DeviceExt;

/// Entry points over the resolve module's own bindings.
const ENTRIES: &str = "
@compute @workgroup_size(64)
fn test_points(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.pixel_count { return; }
    let size = vec2<u32>(params.width, params.height);
    let px = vgs_point_pixel(id.x, size);
    pixel_program[id.x * 2u] = px.y * params.width + px.x;
    pixel_program[id.x * 2u + 1u] = vgs_point_of(px, size);
}

@compute @workgroup_size(1)
fn test_covered_bary() {
    if params.pixel_count != 6u { return; }
    let inside = vgs_covered_bary(vec3<f32>(0.25, 0.25, 0.5));
    let outside = vgs_covered_bary(vec3<f32>(-3.0, 4.5, -0.5));
    for (var k = 0u; k < 3u; k++) {
        pixel_program[k] = bitcast<u32>(inside[k]);
        pixel_program[3u + k] = bitcast<u32>(outside[k]);
    }
}
";

/// Runs `entry` with `params` (the resolve's `Params`) and reads `words` back.
fn run(
    gpu: &Gpu,
    module: &wgpu::ShaderModule,
    entry: &str,
    params: [u32; 8],
    words: u32,
    groups: u32,
) -> Vec<u32> {
    let device = &gpu.device;
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::cast_slice(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: u64::from(words) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);
    let bytes = read_buffer(gpu, &out, u64::from(words) * 4);
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
fn the_shader_helpers_match_their_twins() {
    let Some(gpu) = gpu() else { return };
    let source = format!("{}\n{ENTRIES}", shader_source::resolve(&shared_decode()));
    let module = helio_core::shader::module(&gpu.device, "shared helpers", source.as_str());

    for size in [[1, 1], [7, 3], [9, 17], [64, 40], [61, 53], [250, 31]] {
        let count = size[0] * size[1];
        let got = run(
            &gpu,
            &module,
            "test_points",
            [size[0], size[1], 0, 0, count, 0, 0, 0],
            count * 2,
            count.div_ceil(64),
        );
        for point in 0..count {
            let px = cpu_ref::point_pixel(point, size);
            let at = point as usize * 2;
            assert_eq!(
                got[at],
                px[1] * size[0] + px[0],
                "{size:?}: pixel of point {point}"
            );
            assert_eq!(got[at + 1], point, "{size:?}: point of {px:?}");
        }
    }

    let covered = [0, 0, 0, 0, 6, 0, 0, 0];
    let got = run(&gpu, &module, "test_covered_bary", covered, 6, 1);
    let got: Vec<f32> = got.into_iter().map(f32::from_bits).collect();
    assert_eq!(
        got,
        [0.25, 0.25, 0.5, 0.0, 1.0, 0.0],
        "a centre just outside a sliver stays on it"
    );
}
