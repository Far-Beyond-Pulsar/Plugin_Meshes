//! Asset rows across slot reuse and table growth (headless wgpu; skips when no adapter).
//!
//! The decode reads an asset's lattice (`vg_asset_quant`) and ranges (`vg_asset_bases`) by
//! its slot. Assets released and registered again in another order reuse slots, and enough
//! of them grow the slot tables (buffers copied to larger ones). After every step each live
//! asset's rows must be its own: a row of another asset scales and moves its geometry.

use helio_vg_format::*;
use helio_vg_stream::testing::FakeSource;
use helio_vg_stream::*;
use std::sync::Arc;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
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
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage.min(16),
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            ..wgpu::Limits::default()
        },
        ..Default::default()
    }))
    .ok()
}

fn read_words(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, offset: u64, len: u64) -> Vec<u32> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, offset, &staging, 0, len);
    queue.submit(Some(enc.finish()));
    staging.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let out = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().expect("range")).to_vec();
    staging.unmap();
    out
}

/// A test asset with its own lattice (each asset a different origin and step, as a trunk's and
/// a twig's are).
struct Lattice(FakeSource, GpuAssetQuant);

impl VgeoSource for Lattice {
    fn header(&self) -> VgeoHeader {
        self.0.header()
    }
    fn hierarchy(&self) -> Result<Vec<GpuHierarchyNode>, String> {
        // Every node says whose it is, in its last word too.
        let mut nodes = self.0.hierarchy()?;
        for (i, n) in nodes.iter_mut().enumerate() {
            n.boxes = [GpuNodeBox { center: self.1.origin, half: [i as f32; 3] }; NODE_FANOUT];
        }
        Ok(nodes)
    }
    fn group_refs(&self) -> Result<Vec<GpuGroupRef>, String> {
        self.0.group_refs()
    }
    fn read_page(&self, page_id: u32) -> Result<Vec<u8>, String> {
        self.0.read_page(page_id)
    }
    fn quant(&self) -> GpuAssetQuant {
        self.1
    }
    fn page_deps(&self) -> Result<Vec<Vec<u32>>, String> {
        self.0.page_deps()
    }
    fn root_pages(&self) -> Vec<u32> {
        self.0.root_pages()
    }
}

fn lattice(content: u64) -> Arc<Lattice> {
    let c = content as f32;
    Arc::new(Lattice(
        FakeSource::new(content, 4, 1),
        GpuAssetQuant { origin: [c, -2.0 * c, 0.5 * c], step: 1.0e-4 * (1.0 + c) },
    ))
}

#[test]
fn every_live_slot_keeps_its_own_lattice_and_hierarchy_across_reuse_and_growth() {
    let Some((device, queue)) = device() else {
        eprintln!("no wgpu adapter; skipping");
        return;
    };
    let mut store = VgAssetStore::new(&device, &queue, VgStreamConfig { budget_mb: 64, ..Default::default() });
    let mut live: Vec<(u64, VgAssetHandle)> = Vec::new();
    let check = |store: &VgAssetStore, live: &[(u64, VgAssetHandle)], step: &str| {
        let slots = live.iter().map(|(_, h)| h.slot()).max().map_or(0, |s| s + 1);
        let quant = read_words(&device, &queue, store.buffer(VgBuffer::AssetQuant), 0, u64::from(slots) * 16);
        for &(content, handle) in live {
            let want = lattice(content).1;
            let row = &quant[handle.slot() as usize * 4..handle.slot() as usize * 4 + 4];
            let got = [f32::from_bits(row[0]), f32::from_bits(row[1]), f32::from_bits(row[2]), f32::from_bits(row[3])];
            assert_eq!(
                got,
                [want.origin[0], want.origin[1], want.origin[2], want.step],
                "{step}: asset {content} in slot {} reads another lattice",
                handle.slot()
            );
            let bases = read_words(&device, &queue, store.buffer(VgBuffer::AssetBases), u64::from(handle.slot()) * 16, 16);
            let nodes = lattice(content).hierarchy().unwrap();
            let bytes = std::mem::size_of_val(nodes.as_slice()) as u64;
            let stride = std::mem::size_of::<GpuHierarchyNode>() as u64;
            let got = read_words(&device, &queue, store.buffer(VgBuffer::Hierarchy), u64::from(bases[0]) * stride, bytes);
            assert_eq!(got, bytemuck::cast_slice::<_, u32>(&nodes), "{step}: asset {content} reads another hierarchy");
        }
    };

    // Twelve assets, then half released (slots freed out of order).
    for content in 1..=12u64 {
        live.push((content, store.register(lattice(content)).expect("register")));
    }
    check(&store, &live, "first twelve");
    for content in [2u64, 7, 3, 11, 5, 9] {
        let at = live.iter().position(|(c, _)| *c == content).unwrap();
        store.release(live.remove(at).1);
    }
    check(&store, &live, "after releases");
    // New assets reuse the freed slots, then outgrow the slot tables (16 rows at first).
    for content in 13..=40u64 {
        live.push((content, store.register(lattice(content)).expect("register")));
        if content == 18 {
            check(&store, &live, "freed slots reused");
        }
    }
    for _ in 0..4 {
        store.update();
    }
    check(&store, &live, "after growth");
    // Released assets registered again (the layer toggled off and on) land on whatever is free.
    for content in [7u64, 2, 11] {
        live.push((content, store.register(lattice(content)).expect("register again")));
    }
    check(&store, &live, "registered again");
}
