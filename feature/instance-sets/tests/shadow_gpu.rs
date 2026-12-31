//! The shadow faces' stages on the GPU: which casters a face past its triangle budget keeps.

use bytemuck::Zeroable;
use glam::Vec3;
use helio_light_api::GpuShadowMatrix;
use helio_mesh_api::instance_set_rows::*;
use helio_mesh_api::{random_of, sort_into_cells, MeshInstanceRecord};
use helio_pass_instance_sets::shadow::{FaceJob, Faces, SNIPPETS, SOURCE};
use wgpu::util::DeviceExt;

/// `W_KEPT` and the first face's counters of the shader.
const W_KEPT: usize = 9;
const F_TRIANGLES: usize = 17;
const F_LEFT_OUT: usize = 20;
/// Bytes of the buffers the stages write, in binding order from 7.
const WRITTEN: [u64; 7] = [
    16 << 10,
    1 << 20,
    1 << 20,
    1 << 20,
    1 << 20,
    1 << 20,
    1 << 12,
];

const MESH_TRIANGLES: u32 = 6_400;
const BUDGET: u32 = 4_000_000;

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: std::env::var_os("HELIO_TEST_FALLBACK_ADAPTER").is_some(),
        ..Default::default()
    }))
    .ok()?;
    let limits = adapter.limits();
    if limits.max_storage_buffers_per_shader_stage < 13 {
        eprintln!("skipping: the adapter binds too few buffers");
        return None;
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .ok()
}

/// Ten thousand pieces of one size over a square of 200 metres.
fn pieces() -> Vec<MeshInstanceRecord> {
    (0..10_000)
        .map(|i| {
            let at = [
                (i % 100) as f32 * 2.0 - 99.0,
                0.0,
                (i / 100) as f32 * 2.0 - 99.0,
            ];
            MeshInstanceRecord::new(
                at,
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                random_of(at),
            )
            .unwrap()
        })
        .collect()
}

/// What a face straight above draws of `sets`: each caster's place and what it is enlarged by, in the
/// order of the places, and how many it leaves out.
fn drawn(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sets: &[Vec<MeshInstanceRecord>],
    proxy_texels: f32,
) -> (Vec<[u32; 4]>, u32) {
    let (mut cells, mut records) = (Vec::new(), Vec::new());
    for (owner, own) in sets.iter().enumerate() {
        let mut own = own.clone();
        for cell in sort_into_cells(&mut own) {
            let held = &own[cell.first as usize..(cell.first + cell.count) as usize];
            cells.push(MeshSetCell::new(
                &cell,
                held,
                records.len() as u32,
                owner as u32,
            ));
        }
        records.extend(own);
    }
    let object = MeshSetPlace::new(glam::DMat4::IDENTITY);
    let row = MeshSetRow {
        object,
        prev_object: object,
        mesh_min: [-0.5; 3],
        mesh_max: [0.5; 3],
        flags: MESH_SET_ENABLED | MESH_SET_CASTS_SHADOW,
        section_count: 1,
        triangles: MESH_TRIANGLES,
        proxy_texels,
        ..Default::default()
    };
    let view = glam::camera::rh::view::look_at_mat4(Vec3::Y * 50.0, Vec3::ZERO, Vec3::Z);
    let proj =
        glam::camera::rh::proj::directx::orthographic(-128.0, 128.0, -128.0, 128.0, 0.1, 100.0);
    let matrix = GpuShadowMatrix {
        light_view_proj: (proj * view).to_cols_array(),
        ..GpuShadowMatrix::zeroed()
    };
    let (origin_hi, _) = helio_scene_join::origin_pair(glam::DVec3::ZERO);
    let mut faces = Faces {
        origin_hi,
        cells: cells.len() as u32,
        faces: 1,
        groups: 1,
        draws: 1,
        instances: 1 << 16,
        entries: 1 << 16,
        share: 1,
        coarse: 1,
        ..Default::default()
    };
    // In units of 64 triangles.
    faces.each[0] = FaceJob {
        triangles: BUDGET / 64,
        ..Default::default()
    };

    let read_only = [
        bytemuck::bytes_of(&matrix).to_vec(),
        vec![0; 16],
        bytemuck::cast_slice(&cells).to_vec(),
        bytemuck::cast_slice(&vec![row; sets.len()]).to_vec(),
        bytemuck::cast_slice(&records).to_vec(),
        bytemuck::bytes_of(&MeshSetDraw {
            index_count: 36,
            ..Default::default()
        })
        .to_vec(),
    ];
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&faces),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let inputs = read_only.iter().map(|bytes| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE,
        })
    });
    let outputs = WRITTEN.iter().map(|size| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: *size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let buffers: Vec<wgpu::Buffer> = std::iter::once(uniform)
        .chain(inputs)
        .chain(outputs)
        .collect();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &(0..buffers.len() as u32)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match binding {
                        0 => wgpu::BufferBindingType::Uniform,
                        _ => wgpu::BufferBindingType::Storage {
                            read_only: binding < 7,
                        },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>(),
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &buffers
            .iter()
            .enumerate()
            .map(|(at, buffer)| wgpu::BindGroupEntry {
                binding: at as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
    });
    let over = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let module = helio_core::shader::module_with(device, "Casters", SOURCE, &SNIPPETS);
    let mut encoder = device.create_command_encoder(&Default::default());
    let all_cells = cells.len() as u32;
    for (entry, groups) in [
        ("cs_cells", all_cells.div_ceil(64)),
        ("cs_measure", all_cells),
        ("cs_cut", 1),
        ("cs_instances", all_cells),
    ] {
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&over),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let work: Vec<u32> = read(device, queue, &buffers[7]);
    let kept: Vec<[u32; 4]> = read(device, queue, &buffers[9]);
    assert!(work[F_TRIANGLES] <= BUDGET / 64, "within the budget");
    let mut casters: Vec<[u32; 4]> = kept[..work[W_KEPT] as usize]
        .iter()
        .map(|kept| {
            let [x, y, z] = records[kept[0] as usize].position.map(f32::to_bits);
            [x, y, z, kept[2]]
        })
        .collect();
    casters.sort_unstable();
    (casters, work[F_LEFT_OUT])
}

fn read<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Vec<T> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::pod_collect_to_vec(&mapped)
}

/// Splitting a set, or loading its parts in another order, moves the records in their buffer. The
/// casters that share their shadows past the budget are the same ones, or the shadows would jump.
#[test]
fn the_casters_past_the_budget_do_not_depend_on_how_the_sets_are_split() {
    let Some((device, queue)) = gpu() else { return };
    let pieces = pieces();
    let (one, left_out) = drawn(&device, &queue, std::slice::from_ref(&pieces), 0.0);
    println!("{} drawn, {left_out} left out", one.len());
    assert!(
        one.len() > 200 && left_out as usize + one.len() == pieces.len(),
        "{} drawn, {left_out} left out",
        one.len()
    );
    let mut parts: Vec<Vec<MeshInstanceRecord>> = pieces.chunks(90).map(<[_]>::to_vec).collect();
    assert_eq!(
        drawn(&device, &queue, &parts, 0.0).0,
        one,
        "in {} sets",
        parts.len()
    );
    parts.reverse();
    assert_eq!(
        drawn(&device, &queue, &parts, 0.0).0,
        one,
        "in another order"
    );
}

/// Past the budget, casters whose box stands for them are drawn as their boxes: all of them, none
/// enlarged, where as meshes most are left out.
#[test]
fn past_the_budget_boxes_are_drawn_before_any_caster_is_left_out() {
    let Some((device, queue)) = gpu() else { return };
    let pieces = pieces();
    let (boxes, left_out) = drawn(&device, &queue, std::slice::from_ref(&pieces), 1e6);
    assert_eq!((boxes.len(), left_out), (pieces.len(), 0));
    assert!(
        boxes.iter().all(|caster| f32::from_bits(caster[3]) == 1.0),
        "none is drawn larger"
    );
}
