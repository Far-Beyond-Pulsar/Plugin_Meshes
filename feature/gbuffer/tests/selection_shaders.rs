//! The meshes' selection programs are valid WGSL once their snippets (and the
//! prelude) are resolved, validated without a device.

fn validate(name: &str, source: &str, snippets: &[helio_core::shader::ShaderSnippet]) {
    let resolved = helio_core::shader::resolve_with(source, snippets);
    let module = naga::front::wgsl::parse_str(&resolved)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&resolved)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
}

#[test]
fn the_selection_select_program_validates() {
    validate(
        "selection select",
        include_str!("../shaders/selection_select.wgsl"),
        &[helio_mesh_api::DRAW_ROWS_SNIPPET],
    );
}

#[test]
fn the_selection_mask_program_validates() {
    validate(
        "selection mask",
        include_str!("../shaders/selection_mask.wgsl"),
        &[
            helio_mesh_api::DRAW_ROWS_SNIPPET,
            helio_mesh_api::SKINNING_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
        ],
    );
}

/// The selected draws are the hardware's indexed indirect args, as the
/// shader writes them.
#[test]
fn a_selected_draw_is_one_indexed_indirect_record() {
    assert_eq!(
        std::mem::size_of::<helio_mesh_api::DrawIndexedIndirectArgs>(),
        20
    );
}

/// A draw's instance walk ends at the slot table, so a garbage indirect count
/// cannot keep one thread running until the driver resets the device.
#[test]
fn a_draw_s_instance_walk_ends_at_the_slot_table() {
    let source = include_str!("../shaders/selection_select.wgsl");
    assert!(source.contains(
        "let drawn = min(draw.instance_count, slots - min(draw.first_instance, slots));"
    ));
    assert!(source.contains("i < drawn;"));
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()
}

/// A selected instance whose mesh has a ready impostor, or which virtual geometry
/// draws, is outlined even though the cull left it out of the culled draws; a
/// selected one of neither kind is taken from the culled draws, wherever in a crowd's
/// draw it stands, and none is taken twice.
#[test]
fn a_selected_instance_another_drawer_draws_is_still_selected() {
    use wgpu::util::DeviceExt;
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let storage = |words: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    // One group: 1 and 2 have an impostor, virtual geometry draws 3 and 4, and 5
    // is both (all culled away); the others are visible. Selected are 0, 1, 3, 5
    // and 150.
    const CROWD: u32 = 200;
    let flags = |i: u32| match i {
        1 | 2 => helio_mesh_api::INSTANCE_FLAG_IMPOSTOR_READY,
        3 | 4 => helio_mesh_api::INSTANCE_FLAG_CLASSIC_SUPPRESSED,
        5 => {
            helio_mesh_api::INSTANCE_FLAG_IMPOSTOR_READY
                | helio_mesh_api::INSTANCE_FLAG_CLASSIC_SUPPRESSED
        }
        _ => 0,
    };
    let mut instances = vec![0u32; CROWD as usize * 52];
    for (i, instance) in (0..CROWD).zip(instances.chunks_exact_mut(52)) {
        instance[50] = flags(i);
        instance[51] = i;
    }
    let visible: Vec<u32> = (0..CROWD).filter(|i| flags(*i) == 0).collect();
    let is_selected = |i: u32| u32::from([0, 1, 3, 5, 150].contains(&i));
    let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        // draw_capacity, out_capacity, gpu_count, count_word
        contents: bytemuck::cast_slice(&[1u32, 8, 0, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let draws = storage(&[36, visible.len() as u32, 0, 0, 0]);
    let draw_count = storage(&[0]);
    let compacted = storage(&visible);
    let instances = storage(&instances);
    let owners = storage(&(1..=CROWD).collect::<Vec<_>>());
    let object_selected = storage(&(0..CROWD).map(is_selected).collect::<Vec<_>>());
    let selected_draws = storage(&[0; 8 * 5]);
    let selected_count = storage(&[0; 4]);
    let remote = storage(&[0; CROWD as usize]);
    let selected = storage(&[0; 16]);
    // index_count, first_index, vertex_offset, first_instance, instance_count
    let groups = storage(&[36, 0, 0, 0, CROWD]);
    let buffers = [
        &params,
        &draws,
        &draw_count,
        &compacted,
        &instances,
        &owners,
        &object_selected,
        &selected_draws,
        &selected_count,
        &remote,
        &selected,
        &groups,
    ];
    let source = helio_core::shader::resolve_with(
        include_str!("../shaders/selection_select.wgsl"),
        &[helio_mesh_api::DRAW_ROWS_SNIPPET],
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    for (entry, bindings) in [
        ("cs_select", &[0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10][..]),
        ("cs_select_left_out", &[0, 4, 5, 6, 7, 8, 9, 10, 11][..]),
    ] {
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let entries: Vec<_> = bindings
            .iter()
            .map(|&binding| wgpu::BindGroupEntry {
                binding,
                resource: buffers[binding as usize].as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    let read_back = |from: &wgpu::Buffer, encoder: &mut wgpu::CommandEncoder| {
        let to = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: from.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(from, 0, &to, 0, from.size());
        to
    };
    let count = read_back(&selected_count, &mut encoder);
    let rows = read_back(&selected, &mut encoder);
    queue.submit([encoder.finish()]);
    let words = |buffer: &wgpu::Buffer| -> Vec<u32> {
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the device");
        let data = buffer.slice(..).get_mapped_range().expect("mapped");
        bytemuck::cast_slice(&data).to_vec()
    };
    let count = words(&count)[0];
    let rows = words(&rows);
    let mut drawn: Vec<(u32, u32)> = (0..count as usize)
        .map(|k| (rows[k * 2], rows[k * 2 + 1]))
        .collect();
    drawn.sort_unstable();
    assert_eq!(drawn, [(0, 1), (1, 1), (3, 1), (5, 1), (150, 1)]);
}
