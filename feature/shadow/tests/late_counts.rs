//! Without a GPU draw count the movable casters are drawn with a count read back
//! frames late, and a face drawn with the old one is retired as clean.
//! `shadow_dirty.wgsl` therefore dirties every face again once that count
//! changes. Runs its `casters` step on the GPU, with a live count that rests.

use wgpu::util::DeviceExt;

const FACES: usize = 6;
const MAX_FACES: usize = helio_light_api::MAX_SHADOW_FACES;

/// The faces' dirty words, movable counts and page masks after one `casters`
/// step over clean faces.
fn casters(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    late_count_changed: u32,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let source = helio_core::shader::resolve_with(
        include_str!("../../shadow-dirty/shaders/shadow_dirty.wgsl"),
        &[
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_mesh_api::DRAW_ROWS_SNIPPET,
            helio_mesh_api::SKINNING_SNIPPET,
            helio_mesh_api::SKIN_REACH_SNIPPET,
            helio_mesh_api::FRUSTUM_SNIPPET,
            helio_mesh_api::SHADOW_PAGES_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
        ],
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shadow_dirty"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("shadow_dirty casters"),
        layout: None,
        module: &module,
        entry_point: Some("casters"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |words: &[u32], usage: wgpu::BufferUsages| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage: usage | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let storage = |words: &[u32]| buffer(words, wgpu::BufferUsages::STORAGE);
    // `LightMatrix` is 24 words.
    let matrices = storage(&[0; FACES * 24]);
    let dirty = storage(&[0; FACES]);
    let counts = storage(&vec![0; 3 * MAX_FACES]);
    let uniforms = buffer(
        &[FACES as u32, 1, late_count_changed, 0],
        wgpu::BufferUsages::UNIFORM,
    );
    let light_dirty = storage(&[0]);
    // One live movable caster, as in the frame before.
    let batch_counts = storage(&[1, 0, 1, 0]);
    let last_count = storage(&[1]);
    let pages = storage(&[0; FACES * 2]);
    let entries = [
        (3, &matrices),
        (4, &dirty),
        (5, &counts),
        (6, &uniforms),
        (7, &light_dirty),
        (9, &batch_counts),
        (10, &last_count),
        (11, &pages),
    ]
    .map(|(binding, buffer)| wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let read = |src: &wgpu::Buffer, words: usize| {
        let bytes = words as u64 * 4;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
        queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = staging.slice(..).get_mapped_range().unwrap();
        bytemuck::cast_slice::<u8, u32>(&mapped).to_vec()
    };
    (
        read(&dirty, FACES),
        read(&counts, FACES),
        read(&pages, FACES * 2),
    )
}

#[test]
fn a_late_count_that_changed_dirties_every_face_again() {
    let device = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    });
    let Some((device, queue)) = device else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: late shadow counts");
        return;
    };
    let (dirty, ..) = casters(&device, &queue, 0);
    assert_eq!(dirty, [0; FACES], "nothing changed");
    let (dirty, counts, pages) = casters(&device, &queue, 1);
    assert_eq!(dirty, [1; FACES], "the dynamic layer alone");
    assert_eq!(counts, [1; FACES]);
    assert_eq!(pages, [u32::MAX; FACES * 2]);
}
