//! The WGSL thinning rules (`THINNING_WGSL`) give the Rust rules' answers bit for bit, run on a
//! software adapter. Skipped (it says so) where the machine has none: it never takes the machine's GPU.

use helio_clade_format::thinning::{
    density_for, part_rank, rank_of, span_density, span_survives_at, survives_at, PieceKind,
    PlantTuning, Tuning, THINNING_WGSL,
};

const N: u32 = 65_536;
/// Words the shader writes an item.
const WORDS: u32 = 8;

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

/// The inputs of item `i`, the same in the shader below.
fn inputs(i: u32) -> (u32, f32, u32, f32) {
    let index = i.wrapping_mul(7919).wrapping_add(13);
    let density = (i % 1001) as f32 / 1000.0;
    let frame = i / 7;
    let px = (i % 97) as f32 * 0.05;
    (index, density, frame, px)
}

#[test]
fn wgsl_thinning_matches_rust() {
    let Some((device, queue)) = software_device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let tuning = Tuning::DEFAULT
        .to_gpu()
        .map(|x| format!("{x:?}"))
        .join(", ");
    let source = format!(
        "{THINNING_WGSL}
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if i >= {N}u {{ return; }}
    let index = i * 7919u + 13u;
    let density = f32(i % 1001u) / 1000.0;
    let frame = i / 7u;
    let px = f32(i % 97u) * 0.05;
    let rank = mp_rank_of(index);
    let at = i * {WORDS}u;
    out[at] = rank;
    out[at + 1u] = select(0u, 1u, mp_survives_at(rank, density, frame, true));
    out[at + 2u] = select(0u, 1u, mp_survives_at(rank, density, frame, false));
    out[at + 3u] = bitcast<u32>(mp_density_for(px, 2.0, 3.0));
    let offset = mp_rank_of(~i);
    let extent = mp_rank_of(i) >> (i % 32u);
    out[at + 4u] = mp_part_rank(index, offset);
    out[at + 5u] = select(0u, 1u, mp_span_survives_at(rank + offset, extent, density, frame, true));
    out[at + 6u] = select(0u, 1u, mp_span_survives_at(rank + offset, extent, density, frame, false));
    let kind = MpPieceKind(0.02 + f32(i % 13u) * 0.01, f32(i % 5u) * 0.001, (i % 2u) * MP_KIND_FOLIAGE, (i % 4u) << 18u | ((i / 4u) % 4u) << 23u);
    let t = MpTuning({tuning});
    out[at + 7u] = bitcast<u32>(mp_span_density(kind, 1.0 + f32(i % 401u), t));
}}"
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("thinning"),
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
    let bytes = u64::from(N * WORDS * 4);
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
        pass.dispatch_workgroups(N / 64, 1, 1);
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
    for i in 0..N {
        let (index, density, frame, px) = inputs(i);
        let rank = rank_of(index);
        let at = (i * WORDS) as usize;
        assert_eq!(data[at], rank, "rank of {index}");
        assert_eq!(
            data[at + 1] != 0,
            survives_at(rank, density, Some(frame)),
            "temporal {i}"
        );
        assert_eq!(
            data[at + 2] != 0,
            survives_at(rank, density, None),
            "static {i}"
        );
        assert_eq!(
            f32::from_bits(data[at + 3]),
            density_for(px, 2.0, 3.0),
            "density {i}"
        );
        let (offset, extent) = (rank_of(!i), rank_of(i) >> (i % 32));
        assert_eq!(data[at + 4], part_rank(index, offset), "part rank {i}");
        let start = rank.wrapping_add(offset);
        assert_eq!(
            data[at + 5] != 0,
            span_survives_at(start, extent, density, Some(frame)),
            "temporal span {i}"
        );
        assert_eq!(
            data[at + 6] != 0,
            span_survives_at(start, extent, density, None),
            "static span {i}"
        );
        // The span's density divides, which a GPU rounds as it likes: the same to a few ulps.
        let plant = PlantTuning::from_word((i % 4) << 18 | (i / 4 % 4) << 23)
            .expect("a cap and a width code");
        let kind = PieceKind {
            radius: 0.02 + (i % 13) as f32 * 0.01,
            tube_radius: (i % 5) as f32 * 0.001,
            needle: false,
            solid: false,
            foliage: i % 2 == 1,
            plant,
        };
        let (got, want) = (
            f32::from_bits(data[at + 7]),
            span_density(&kind, 1.0 + (i % 401) as f32, &Tuning::DEFAULT),
        );
        assert!(
            (got - want).abs() <= want * 2.0e-6,
            "span density {i}: {got} against {want}"
        );
    }
}
