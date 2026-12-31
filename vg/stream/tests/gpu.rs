//! Headless wgpu test of the store: pool uploads, residency table, shader
//! request append, readback decode, and streaming of requested pages.
//! Skips (passes) when no adapter is available.

use helio_vg_format::*;
use helio_vg_stream::testing::FakeSource;
use helio_vg_stream::*;
use std::sync::Arc;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok()?;
    let limits = adapter.limits();
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_storage_buffers_per_shader_stage:
                limits.max_storage_buffers_per_shader_stage.min(16),
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            ..wgpu::Limits::default()
        },
        ..Default::default()
    }))
    .ok()
}

fn read_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    offset: u64,
    len: u64,
) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, offset, &staging, 0, len);
    queue.submit(Some(enc.finish()));
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let out = staging
        .slice(..)
        .get_mapped_range()
        .expect("range")
        .to_vec();
    staging.unmap();
    out
}

const PAGES: u32 = 12;
const ROOTS: u32 = 2;

#[test]
fn contended_feedback_keeps_the_largest_error_of_every_page() {
    let Some((device, queue)) = device() else {
        eprintln!("no wgpu adapter; skipping");
        return;
    };
    let layout = FeedbackLayout::new(128);
    let feedback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("contended page feedback"),
        size: layout.total_bytes(),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let residency = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("feedback test residency"),
        size: 128 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let pages: Vec<u32> = (0..128)
        .map(|p| if p < 32 { p } else { PAGE_NOT_RESIDENT })
        .collect();
    queue.write_buffer(&residency, 0, bytemuck::cast_slice(&pages));
    let source = format!(
        "const VG_PAGE_NOT_RESIDENT: u32 = 0xffffffffu;
         @group(0) @binding(0) var<storage, read_write> vg_feedback: array<atomic<u32>>;
         @group(0) @binding(1) var<storage, read> vg_residency: array<u32>;
         {}
         @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
             let page = id.x % 128u;
             vg_want_page(page, 0.5);
             vg_want_page(page, f32(1u + (id.x / 128u) % (page + 1u)) * 0.51);
             if id.x < 128u {{ vg_use_page(page, 0.0); }}
         }}",
        WGSL_FEEDBACK
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("contended feedback"),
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
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: feedback.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: residency.as_entire_binding(),
            },
        ],
    });
    // Page p is wanted at every error up to (p + 1) * 0.51 thresholds at once, in
    // no order; repeated dispatches meet bits already set, a new epoch none.
    for _ in 0..2 {
        queue.write_buffer(&feedback, 0, &vec![0; layout.total_bytes() as usize]);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            for _ in 0..3 {
                pass.dispatch_workgroups(1024, 1, 1);
            }
        }
        queue.submit([enc.finish()]);
        let bytes = read_buffer(&device, &queue, &feedback, 0, layout.total_bytes());
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        let want: Vec<(u32, u8)> = (0..128)
            .map(|p| (p, feedback::error_class((p + 1) as f32 * 0.51)))
            .collect();
        assert_eq!(feedback::decode(&words, 128).wanted, want);
    }
}

fn shader() -> String {
    format!(
        "{}\n@group(1) @binding(0) var<storage, read_write> out_slots: array<u32>;\n\
         @compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
            if (id.x < {PAGES}u) {{ out_slots[id.x] = vg_use_page(vg_page_base(0u) + id.x, 2.0); }}\n\
         }}",
        prelude_wgsl(0, 0)
    )
}

#[test]
fn streams_requested_pages_through_the_gpu() {
    let Some((device, queue)) = device() else {
        eprintln!("no wgpu adapter; skipping");
        return;
    };
    let mut store = VgAssetStore::new(
        &device,
        &queue,
        VgStreamConfig {
            budget_mb: 4,
            initial_slots: 4,
            grow_chunk_slots: 4,
            ..Default::default()
        },
    );
    let src = Arc::new(FakeSource::new(42, PAGES, ROOTS));
    let h = store.register(src).expect("register");
    assert_eq!(h.slot(), 0);
    assert!(!store.is_ready(h));
    for _ in 0..2000 {
        store.update();
        if store.is_ready(h) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(store.is_ready(h), "root pages never became resident");
    let base = store.global_page(h, 0).unwrap();

    // Pool contents of root pages match the source bytes.
    for local in 0..ROOTS {
        let slot = store.page_slot(base + local).expect("root resident");
        let bytes = read_buffer(
            &device,
            &queue,
            store.buffer(VgBuffer::PagePool),
            u64::from(slot) * u64::from(PAGE_BYTES),
            u64::from(PAGE_BYTES),
        );
        assert_eq!(
            bytes,
            FakeSource::new(42, PAGES, ROOTS).read_page(local).unwrap()
        );
    }

    // Shader: every page resolves a slot or appends a request.
    let layout = VgAssetStore::bind_group_layout(&device, VgBindKind::Compute, 0);
    let out_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vg stream test"),
        source: wgpu::ShaderSource::Wgsl(shader().into()),
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout), Some(&out_layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(PAGES) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let out_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &out_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });

    let run = |store: &mut VgAssetStore| -> Vec<u32> {
        let bg = store.create_bind_group(&layout, VgBindKind::Compute, 0);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.set_bind_group(1, &out_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        store.record_feedback_readback(&mut enc);
        queue.submit(Some(enc.finish()));
        store.after_submit();
        bytemuck::pod_collect_to_vec(&read_buffer(&device, &queue, &out, 0, u64::from(PAGES) * 4))
    };

    let first = run(&mut store);
    for i in 0..PAGES {
        let expect = store.page_slot(base + i).unwrap_or(PAGE_NOT_RESIDENT);
        assert_eq!(first[i as usize], expect, "page {i} slot as seen by shader");
    }
    assert!(first[ROOTS as usize..]
        .iter()
        .all(|&s| s == PAGE_NOT_RESIDENT));

    // Feedback arrives asynchronously; keep stepping until every page streams in
    // (pool limit is 32 slots, the asset has 12 pages).
    let mut last = first;
    for _ in 0..4000 {
        store.update();
        last = run(&mut store);
        if last.iter().all(|&s| s != PAGE_NOT_RESIDENT) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(
        last.iter().all(|&s| s != PAGE_NOT_RESIDENT),
        "pages never streamed in: {last:?}"
    );

    // Residency table on the GPU agrees with the CPU view; slots are distinct.
    let table: Vec<u32> = bytemuck::pod_collect_to_vec(&read_buffer(
        &device,
        &queue,
        store.buffer(VgBuffer::Residency),
        u64::from(base) * 4,
        u64::from(PAGES) * 4,
    ));
    let mut slots = table.clone();
    slots.sort_unstable();
    slots.dedup();
    assert_eq!(slots.len(), PAGES as usize);
    for i in 0..PAGES {
        assert_eq!(table[i as usize], store.page_slot(base + i).unwrap());
    }
    let s = store.stats();
    assert_eq!(s.resident_pages, PAGES);
    assert!(s.pool_buffer_bytes >= u64::from(PAGES) * u64::from(PAGE_BYTES));
    assert!(
        store.bind_version() > 7,
        "pool growth must bump a buffer version"
    );

    // Release frees the table entries.
    store.release(h);
    let table: Vec<u32> = bytemuck::pod_collect_to_vec(&read_buffer(
        &device,
        &queue,
        store.buffer(VgBuffer::Residency),
        u64::from(base) * 4,
        u64::from(PAGES) * 4,
    ));
    assert!(table.iter().all(|&v| v == PAGE_NOT_RESIDENT));
    assert_eq!(store.stats().resident_pages, 0);
}

/// A plant's hundreds of prototypes are asked for in one frame; they register over several, as many a
/// streaming step as root pages upload in one, not all at once on the frame that asked.
#[test]
fn requested_assets_register_a_bounded_number_a_streaming_step() {
    let Some((device, queue)) = device() else {
        eprintln!("no wgpu adapter; skipping");
        return;
    };
    let limit = VgStreamConfig::default().root_uploads_per_frame as usize;
    let runtime = VgRuntime::default();
    for i in 0..limit as u64 + 6 {
        runtime.request_asset(u128::from(i + 1), Arc::new(FakeSource::new(i + 1, 1, 1)));
    }
    let registered = || {
        runtime
            .asset_ready_rows(0)
            .0
            .iter()
            .filter(|row| **row != VgAssetReadyRow::PADDING)
            .count()
    };
    runtime.service(&device, &queue);
    assert_eq!(registered(), limit);
    // A second service before the streaming step (the derivation and the pass both call it).
    runtime.service(&device, &queue);
    assert_eq!(registered(), limit);
    runtime.update(true);
    runtime.service(&device, &queue);
    assert_eq!(registered(), limit + 6);
}

/// The pool's size and its uploads a frame follow the settings while it runs: a smaller pool keeps
/// its pages' bytes and the residency table true and frees the memory, a larger one fills again.
#[test]
fn the_page_pool_follows_its_settings_without_a_restart() {
    let Some((device, queue)) = device() else {
        eprintln!("no wgpu adapter; skipping");
        return;
    };
    const PAGES: u32 = 60;
    let settings = |page_budget_mb, page_uploads| VgRuntimeSettings {
        page_budget_mb,
        page_uploads,
        ..Default::default()
    };
    let runtime = VgRuntime::new(settings(8, 2));
    let source = Arc::new(FakeSource::new(7, PAGES, 2));
    runtime.request_asset(7, source.clone());
    runtime.service(&device, &queue);
    let wanted: Vec<u32> = (0..PAGES).collect();
    let stats = || runtime.with_store(|s| s.stats()).unwrap();
    let step = |frames: usize| {
        let mut most = 0;
        for _ in 0..frames {
            let before = runtime.with_store(|s| s.stats().uploads).unwrap();
            runtime.with_store(|s| s.core_mut().request_local_pages(0, &wanted));
            runtime.update(true);
            most = most.max(runtime.with_store(|s| s.stats().uploads).unwrap() - before);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        most
    };
    for _ in 0..2000 {
        if stats().root_pages_resident == 2 {
            break;
        }
        step(1);
    }
    assert_eq!(step(200), 2, "the uploads of one frame");
    assert_eq!((stats().slot_limit, stats().resident_pages), (64, PAGES));
    assert!(stats().pool_buffer_bytes <= 8 << 20);

    let check = || {
        for local in 0..PAGES {
            let slot = runtime
                .with_store(|s| s.page_slot(page_of(s, local)))
                .unwrap();
            let Some(slot) = slot else { continue };
            let bytes = runtime
                .with_store(|s| {
                    let pool = s.buffer(VgBuffer::PagePool);
                    read_buffer(
                        &device,
                        &queue,
                        pool,
                        u64::from(slot) * u64::from(PAGE_BYTES),
                        4096,
                    )
                })
                .unwrap();
            assert_eq!(
                bytes,
                source.read_page(local).unwrap()[..4096],
                "page {local} in slot {slot}"
            );
            let row = runtime
                .with_store(|s| {
                    let row = u64::from(page_of(s, local)) * 4;
                    read_buffer(&device, &queue, s.buffer(VgBuffer::Residency), row, 4)
                })
                .unwrap();
            assert_eq!(row, slot.to_le_bytes());
        }
    };
    runtime.set_settings(settings(2, 16));
    runtime.update(true);
    assert_eq!((stats().slot_limit, stats().resident_pages), (16, 16));
    assert_eq!(
        stats().pool_buffer_bytes,
        2 << 20,
        "the memory is given back"
    );
    check();

    runtime.set_settings(settings(0, 16));
    assert!(step(200) > 2);
    assert_eq!(stats().resident_pages, PAGES);
    // The automatic size, or what one binding of this device holds.
    let limits = device.limits();
    let most = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    assert_eq!(
        stats().slot_limit,
        (helio_vg_stream::pool_size::FLOOR.min(most) / u64::from(PAGE_BYTES)) as u32
    );
    check();
}

/// An asset whose coarsest pages do not fit the pool is not half there: it has
/// no ready row (its host's own geometry stays on screen), it is named, the
/// assets beside it load, and a limit it fits brings it in.
#[test]
fn an_asset_that_does_not_fit_the_pool_is_named_and_comes_when_it_does() {
    let Some((device, queue)) = device() else {
        eprintln!("no wgpu adapter; skipping");
        return;
    };
    let settings = |page_budget_mb| VgRuntimeSettings {
        page_budget_mb,
        ..Default::default()
    };
    let runtime = VgRuntime::new(settings(1));
    // 1 MiB is 8 pages: 20 never fit, 2 do.
    runtime.request_asset(1, Arc::new(FakeSource::new(1, 24, 20)));
    runtime.report_asset(
        1,
        helio_vg_stream::VgAssetReport {
            name: "cathedral".into(),
            ..Default::default()
        },
    );
    runtime.request_asset(2, Arc::new(FakeSource::new(2, 4, 2)));
    let ready = || {
        let rows = runtime.asset_ready_rows(0).0;
        rows.iter()
            .filter(|row| **row != VgAssetReadyRow::PADDING)
            .count()
    };
    let left_out = || -> Vec<String> {
        let reports = runtime.assets_over_budget();
        reports.into_iter().map(|report| report.name).collect()
    };
    for _ in 0..3 {
        runtime.service(&device, &queue);
        runtime.update(true);
    }
    assert_eq!((ready(), left_out()), (1, vec!["cathedral".to_owned()]));
    assert!(runtime.has_asset(1), "still asked for");

    runtime.set_settings(settings(4));
    for _ in 0..3 {
        runtime.update(true);
        runtime.service(&device, &queue);
    }
    assert_eq!((ready(), left_out()), (2, Vec::new()));
}

/// The global id of page `local` of the only asset.
fn page_of(store: &VgAssetStore, local: u32) -> u32 {
    store
        .core()
        .assets()
        .next()
        .expect("the asset")
        .1
        .pages
        .start
        + local
}
