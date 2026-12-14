//! Headless GPU test of a composed instance's bundled clusters (`GpuCluster::FLAG_PARTS`): the
//! hardware and software rasters place each vertex by its own part's row, so a part thinned out
//! this frame draws nothing while its neighbour in the same cluster draws. Skips (passes) when no
//! adapter/device can be created.

use glam::{Mat4, Vec3};
use helio_core::GpuCameraUniforms;
use helio_pass_vg_raster::abi::*;
use helio_pass_vg_raster::stream::PagePool;
use helio_pass_vg_raster::*;
use helio_vg_format::composed::{ComposedHeader, ComposedPart, ROW_PARTS_WORD, ROW_RANK_WORD};
use helio_vg_format::{GpuVgInstance, INST_COMPOSED, INST_ENABLED};
use wgpu::util::DeviceExt;

const W: u32 = 64;
const H: u32 = 64;
/// `MP_KIND_FOLIAGE` of the part rules: thinned by `min_part_px`.
const KIND_FOLIAGE: u32 = 4;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: std::env::var_os("HELIO_TEST_FALLBACK_ADAPTER").is_some(),
        ..Default::default()
    }))
    .ok()?;
    let want = wgpu::Features::INDIRECT_FIRST_INSTANCE;
    if !adapter.features().contains(want) {
        eprintln!("skipping: INDIRECT_FIRST_INSTANCE unavailable");
        return None;
    }
    let opt = optional_features() & adapter.features();
    let features = want | if supports_int64_atomics(opt) { opt } else { wgpu::Features::empty() };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("vg-raster composed test"),
        required_features: features,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("wgpu error: {e:?}")));
    Some(Gpu { device, queue })
}

/// A flat n x n grid of CCW triangles on plane z, from vertex `base`.
fn grid(x0: f32, y0: f32, size: f32, z: f32, n: usize, base: u8) -> (Vec<[f32; 3]>, Vec<[u8; 3]>) {
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([x0 + size * i as f32 / n as f32, y0 + size * j as f32 / n as f32, z]);
        }
    }
    let at = |i: usize, j: usize| base + (j * (n + 1) + i) as u8;
    let mut tris = Vec::new();
    for j in 0..n {
        for i in 0..n {
            tris.push([at(i, j), at(i + 1, j), at(i, j + 1)]);
            tris.push([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    (pos, tris)
}

/// Two parts side by side in one cluster: part 0 on the left, part 1 on the right.
fn two_parts(y0: f32, n: usize) -> (Vec<[f32; 3]>, Vec<[u8; 3]>, Vec<u8>) {
    let (mut pos, mut tris) = grid(-0.9, y0, 0.7, -2.0, n, 0);
    let first = pos.len();
    let (p1, t1) = grid(0.2, y0, 0.7, -2.0, n, first as u8);
    pos.extend(p1);
    tris.extend(t1);
    let parts = (0..pos.len()).map(|v| u8::from(v >= first)).collect();
    (pos, tris, parts)
}

fn buffer_init<T: bytemuck::Pod>(g: &Gpu, label: &str, data: &[T], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(data), usage })
}

fn read_vis(g: &Gpu, tex: &wgpu::Texture) -> Vec<u32> {
    let bpr = W * 4;
    let rb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vis readback"),
        size: (bpr * H) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(H) } },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    g.queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    rb.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let v = rb.slice(..).get_mapped_range().unwrap().to_vec();
    rb.unmap();
    bytemuck::cast_slice(&v).to_vec()
}

/// The software raster's 64-bit keys (`VgTargets::sw_keys`): the visibility id in the low word, 0
/// where it drew nothing. The software raster writes these, not the visibility target.
fn read_keys(g: &Gpu, keys: &wgpu::Buffer) -> Vec<u64> {
    let size = u64::from(W * H * 8);
    let rb = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("keys readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(keys, 0, &rb, 0, size);
    g.queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    rb.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let v = rb.slice(..).get_mapped_range().unwrap().to_vec();
    rb.unmap();
    bytemuck::cast_slice(&v).to_vec()
}

/// Covered pixels per (cluster, half): `[hw left, hw right, sw left, sw right]`, with part 1's
/// kind `kind1` (part 0 never thins).
fn covered(g: &Gpu, kind1: u32) -> [u32; 4] {
    let mut pool = PagePool::default();
    // Cluster 0: two 4x4 grids (64 triangles), the hardware raster; cluster 1: two 2x2 grids,
    // the software raster. Both bundle part rows 0 (left) and 1 (right).
    let (p, t, parts) = two_parts(0.1, 4);
    pool.push_with_parts(&p, &t, 0, 0, 0, &parts);
    let (p, t, parts) = two_parts(-0.8, 2);
    pool.push_with_parts(&p, &t, 0, 0, 0, &parts);
    let built = pool.build();

    let view = Mat4::IDENTITY;
    let proj = helio_core::depth::perspective(std::f32::consts::FRAC_PI_2, 1.0, 0.1);
    let camera = GpuCameraUniforms::new(view, proj, Vec3::ZERO, 0.1, 1000.0, 0, [0.0, 0.0], proj * view);
    let st = wgpu::BufferUsages::STORAGE;
    let mut pages = built.bytes.clone();
    pages.extend_from_slice(&[0u8; 16]);
    let inst = GpuVgInstance { asset_slot: 0, flags: INST_ENABLED | INST_COMPOSED, lod_error_scale: 1.0, object_row: 0 };
    // A composed object row: identity transform, part rows from 0, ranks from 0.
    let mut row = [0u32; 60];
    for (k, v) in Mat4::IDENTITY.to_cols_array().iter().enumerate() {
        row[4 + k] = v.to_bits();
    }
    row[ROW_PARTS_WORD as usize] = 0;
    row[ROW_RANK_WORD as usize] = 0;
    // The part rules: parts under 4 px thin to one in a million (`max_boost` 1000), no rotation.
    let header = ComposedHeader { tuning: [1.0, 1.0, 4.0, 1000.0, 0.0, 0.0, 1.0, 0.0], frame: 0, flags: 0, forced_level: 0, _pad: 0 };
    let part = |centre: [f32; 3], piece: u32, kind: u32| ComposedPart {
        centre,
        radius: if kind == KIND_FOLIAGE { 1.0e-4 } else { 0.35 },
        axis: [0.0; 3],
        tube_radius: 0.0,
        piece,
        kind,
        level_widen: 1.0,
        exponents: 0,
    };
    let mut table: Vec<u8> = bytemuck::bytes_of(&header).to_vec();
    table.extend_from_slice(bytemuck::bytes_of(&part([-0.55, 0.0, -2.0], 0, 0)));
    table.extend_from_slice(bytemuck::bytes_of(&part([0.55, 0.0, -2.0], 1, kind1)));
    let hw_tris = 64;
    let mut hw = [DrawIndirectArgs::default(); 4];
    hw[hw_bin_for_tris(hw_tris)] = DrawIndirectArgs { vertex_count: 3 * HW_BIN_CAPS[hw_bin_for_tris(hw_tris)], instance_count: 1, first_vertex: 0, first_instance: 0 };
    let buffers = (
        buffer_init(g, "camera", &[camera], st),
        buffer_init(g, "pages", &pages, st),
        buffer_init(g, "quant", &[built.quant], st),
        buffer_init(g, "visible", &built.visible, st),
        buffer_init(g, "instances", &[inst], st),
        buffer_init(g, "objects", &[0u32; 60], st),
        buffer_init(g, "composed objects", &row, st),
        buffer_init(g, "composed parts", &table, st),
        buffer_init(g, "hw indirect", &hw, wgpu::BufferUsages::INDIRECT),
        buffer_init(g, "sw meta", &[SwMeta { first: 1, count: 1, _pad: [0; 2] }], st),
        buffer_init(g, "sw dispatch", &sw_dispatch_args(1), wgpu::BufferUsages::INDIRECT),
    );
    let hw_ranges = buffer_init(g, "hw ranges", &[0u32; 8], wgpu::BufferUsages::VERTEX);
    let raster = VgRaster::new(&g.device, VgRasterConfig::default());
    let mut targets = VgTargets::new(&g.device, W, H, &raster);
    let inputs = VgRasterInputs {
        camera: &buffers.0,
        view_index: 0,
        pages: &buffers.1,
        asset_quant: &buffers.2,
        visible: &buffers.3,
        vg_instances: &buffers.4,
        objects: &buffers.5,
        composed: Some((&buffers.6, &buffers.7)),
        hw_indirect: &buffers.8,
        hw_indirect_offset: 0,
        // Every bin's base row 0.
        hw_ranges: &hw_ranges,
        hw_ranges_offset: 0,
        sw_meta: &buffers.9,
        sw_meta_offset_words: 0,
        sw_dispatch: &buffers.10,
        sw_dispatch_offset: 0,
        masked: None,
        clip: None,
    };
    let mut enc = g.device.create_command_encoder(&Default::default());
    raster.encode(&g.device, &g.queue, &mut enc, &mut targets, &inputs);
    g.queue.submit([enc.finish()]);
    let vis = read_vis(g, &targets.vis);
    let keys = read_keys(g, &targets.sw_keys);
    let mut out = [0u32; 4];
    for (i, (&hw, &key)) in vis.iter().zip(&keys).enumerate() {
        // The hardware raster's id, else the software raster's (the clusters do not overlap).
        let v = if hw != VIS_EMPTY || key == 0 { hw } else { key as u32 };
        if v == VIS_EMPTY {
            continue;
        }
        let right = (i as u32 % W) >= W / 2;
        let cluster = helio_vg_format::vis_cluster(v);
        out[cluster as usize * 2 + usize::from(right)] += 1;
    }
    out
}

/// Both parts of each bundled cluster draw while neither thins; a part thinned out draws nothing
/// in either raster, and its neighbour in the same cluster is unchanged.
#[test]
fn a_thinned_part_draws_nothing_and_its_cluster_neighbour_still_draws() {
    let Some(g) = gpu() else { return };
    let kept = covered(&g, 0);
    assert!(kept.iter().all(|&n| n > 20), "every part of both clusters draws: {kept:?}");
    let thinned = covered(&g, KIND_FOLIAGE);
    assert_eq!(thinned[1], 0, "the thinned part draws nothing in the hardware raster: {thinned:?}");
    assert_eq!(thinned[3], 0, "the thinned part draws nothing in the software raster: {thinned:?}");
    assert_eq!((thinned[0], thinned[2]), (kept[0], kept[2]), "its neighbour in the cluster is unchanged");
}
