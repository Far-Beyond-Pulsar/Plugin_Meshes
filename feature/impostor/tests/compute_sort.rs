//! The compute march's tile sort on a GPU: every count, whole workgroups or not, comes out nearest first and
//! holds each reference once. Skipped without a GPU.

mod common;

use common::device;
use wgpu::util::DeviceExt;

/// The sort as the march has it, over its two inputs, and an entry that writes the order back.
fn source() -> String {
    let march = include_str!("../shaders/impostor_compute.wgsl").replace("\r\n", "\n");
    let between = |from: &str, to: &str| {
        let start = march.find(from).unwrap_or_else(|| panic!("no `{from}`"));
        &march[start
            ..start
                + march[start..]
                    .find(to)
                    .unwrap_or_else(|| panic!("no `{to}`"))]
    };
    format!(
        "{}\n{}\n{}
@group(0) @binding(0) var<storage, read_write> refs: array<u32>;
@group(0) @binding(1) var<storage, read> items: array<ImpostorItem>;
@group(0) @binding(2) var<uniform> asked: vec4<u32>;
@compute @workgroup_size(64)
fn cs_test(@builtin(local_invocation_index) lane: u32) {{
    if lane == 0u {{ tile_count = asked.x; }}
    let count = workgroupUniformLoad(&tile_count);
    sort_tile(0u, count, lane);
    workgroupBarrier();
    for (var i = lane; i < count; i += 64u) {{ refs[i] = sorted_index[i]; }}
}}",
        between("struct ImpostorItem {", "const TILE"),
        between("const MOST_SORTED", "\n\n"),
        between(
            "var<workgroup> sorted_depth",
            "// The view-space depth that projects"
        ),
    )
}

#[test]
fn a_tile_is_sorted_nearest_first() {
    let Some((device, queue)) = device() else {
        return;
    };
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sort"),
        source: wgpu::ShaderSource::Wgsl(source().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("sort"),
        layout: None,
        module: &module,
        entry_point: Some("cs_test"),
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
        cache: None,
    });
    let mut state = 12345u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 8
    };
    for count in [2u32, 3, 5, 63, 64, 65, 127, 200, 512, 777, 1024] {
        // Depths with ties, in reversed depth; the reference order starts shuffled over a larger table.
        let depths: Vec<f32> = (0..2048).map(|_| (random() % 300) as f32 / 300.0).collect();
        let refs: Vec<u32> = (0..count).map(|i| (i * 1031 + 7) % 2048).collect();
        let items: Vec<[u32; 8]> = depths
            .iter()
            .map(|d| [0, 0, 0, 0, d.to_bits(), 0, 0, 0])
            .collect();
        let make = |bytes: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage,
            })
        };
        let refs_buffer = make(
            bytemuck::cast_slice(&refs),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let items_buffer = make(bytemuck::cast_slice(&items), wgpu::BufferUsages::STORAGE);
        let asked = make(
            bytemuck::cast_slice(&[count, 0, 0, 0]),
            wgpu::BufferUsages::UNIFORM,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: refs_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: items_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: asked.as_entire_binding(),
                },
            ],
        });
        let back = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(count) * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&refs_buffer, 0, &back, 0, u64::from(count) * 4);
        queue.submit([encoder.finish()]);
        back.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let out: Vec<u32> =
            bytemuck::cast_slice(&back.slice(..).get_mapped_range().unwrap()).to_vec();
        for pair in out.windows(2) {
            assert!(
                depths[pair[0] as usize] >= depths[pair[1] as usize],
                "{count}: {pair:?} out of order"
            );
        }
        let (mut a, mut b) = (out, refs);
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "{count}: each reference once");
    }
}
